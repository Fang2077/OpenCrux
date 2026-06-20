"""
ssh_client.py — Paramiko SSH 工具类

提供:
  - SSH 长连接建立（密码 / 密钥认证）
  - Shell 命令同步执行（返回 stdout + stderr + exit_code）
  - 连接存活检测
  - 连接关闭 & 资源释放

注意：
  - 此类仅作为工具使用，不耦合 LangGraph State
  - 所有方法均为同步（阻塞）调用
"""

import os
import socket
import time
from typing import Optional, Tuple

import paramiko
from paramiko.ssh_exception import SSHException, AuthenticationException

from utils import get_logger, get_env_int


class SSHClient:
    """Paramiko SSH 连接工具类 — 管理单个终端的 SSH 长连接。"""

    def __init__(self, terminal_id: str):
        self._terminal_id = terminal_id
        self._logger = get_logger(terminal_id)
        self._client: Optional[paramiko.SSHClient] = None
        self._host: Optional[str] = None
        self._port: int = 22
        self._connected: bool = False
        self._stream_cb: Optional[callable] = None  # progress callback(chunk: str) -> None

    def set_stream_callback(self, cb: Optional[callable]) -> None:
        """Set a callback for streaming stdout/stderr chunks in real-time."""
        self._stream_cb = cb

    # =========================================================================
    # 连接管理
    # =========================================================================

    def connect(
        self,
        host: str,
        port: int = 22,
        username: str = "root",
        password: Optional[str] = None,
        private_key_path: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> bool:
        """
        建立 SSH 长连接。

        Args:
            host: 目标主机 IP
            port: SSH 端口
            username: 登录用户名
            password: 登录密码（与 private_key_path 二选一）
            private_key_path: 私钥文件路径
            timeout: 连接超时（秒），默认读取 .env SSH_CONNECT_TIMEOUT

        Returns:
            True 表示连接成功
        """
        if timeout is None:
            timeout = get_env_int("SSH_CONNECT_TIMEOUT", 10)

        self._host = host
        self._port = port

        self._client = paramiko.SSHClient()
        self._client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        if not password and not private_key_path:
            self._logger.error("必须提供 password 或 private_key_path")
            return False

        try:
            connect_kwargs: dict = {
                "hostname": host,
                "port": port,
                "username": username,
                "timeout": timeout,
                "banner_timeout": timeout,
                "auth_timeout": timeout,
                "look_for_keys": False,
                "allow_agent": False,
            }

            if private_key_path:
                # 用 key_filename 让 paramiko 自动检测密钥类型（RSA/Ed25519/ECDSA）
                if not os.path.isfile(private_key_path):
                    self._logger.error(f"私钥文件不存在: {private_key_path}")
                    return False
                connect_kwargs["key_filename"] = private_key_path
                if password:
                    # password 既可能是密钥密码，也可能是 keyboard-interactive 回退
                    connect_kwargs["password"] = password

            if password and not private_key_path:
                connect_kwargs["password"] = password

            self._client.connect(**connect_kwargs)
            self._connected = True
            self._logger.info(f"SSH 连接成功: {username}@{host}:{port}")
            return True

        except AuthenticationException as e:
            self._logger.error(f"SSH 认证失败: {e}")
            self._cleanup_client()
            if private_key_path:
                self._logger.info("提示: 尝试 ssh -i %s %s@%s 手动验证密钥是否可用",
                                  private_key_path, username, host)
            return False
        except SSHException as e:
            self._logger.error(f"SSH 连接异常: {e}")
            self._cleanup_client()
            return False
        except EOFError as e:
            self._logger.error(f"SSH 连接被远端关闭: {e}")
            self._cleanup_client()
            return False
        except Exception as e:
            self._logger.error(f"SSH 未知错误: {type(e).__name__}: {e}")
            self._cleanup_client()
            return False

    # =========================================================================
    # 命令执行
    # =========================================================================

    def _read_channel(self, channel, timeout: int) -> tuple[list[str], list[str], bool]:
        """Read stdout/stderr from a channel until exit or timeout.

        Returns (stdout_chunks, stderr_chunks, timed_out).
        """
        stdout_chunks: list[str] = []
        stderr_chunks: list[str] = []
        deadline = time.time() + timeout
        timed_out = False

        while not timed_out and time.time() < deadline:
            if channel.exit_status_ready():
                break
            try:
                if channel.recv_ready():
                    data = channel.recv(8192)
                    if data:
                        text = data.decode("utf-8", errors="replace")
                        stdout_chunks.append(text)
                        if self._stream_cb:
                            try:
                                self._stream_cb(text)
                            except Exception:
                                pass
                if channel.recv_stderr_ready():
                    data = channel.recv_stderr(8192)
                    if data:
                        text = data.decode("utf-8", errors="replace")
                        stderr_chunks.append(text)
                        if self._stream_cb:
                            try:
                                self._stream_cb(text)
                            except Exception:
                                pass
            except socket.timeout:
                continue
            time.sleep(0.03)

        if time.time() >= deadline:
            timed_out = True
            self._logger.warning(
                f"命令超时 ({timeout}s)，强制关闭 SSH channel"
            )
            try:
                channel.close()
            except Exception:
                pass

        # Drain remaining data
        try:
            channel.settimeout(1.0)
            while True:
                if channel.recv_ready():
                    data = channel.recv(4096)
                    if data:
                        text = data.decode("utf-8", errors="replace")
                        stdout_chunks.append(text)
                        if self._stream_cb:
                            try:
                                self._stream_cb(text)
                            except Exception:
                                pass
                elif channel.recv_stderr_ready():
                    data = channel.recv_stderr(4096)
                    if data:
                        text = data.decode("utf-8", errors="replace")
                        stderr_chunks.append(text)
                        if self._stream_cb:
                            try:
                                self._stream_cb(text)
                            except Exception:
                                pass
                else:
                    break
        except Exception:
            pass

        return stdout_chunks, stderr_chunks, timed_out

    def _read_exit_code(self, channel) -> int:
        """Read exit code from channel, returning -1 on failure."""
        try:
            channel.settimeout(5.0)
            return channel.recv_exit_status()
        except Exception:
            return -1

    def execute(self, command: str, timeout: Optional[int] = None) -> Tuple[int, str, str]:
        """
        执行 Shell 命令并返回结果。

        Args:
            command: 待执行的命令
            timeout: 命令超时（秒），默认读取 SSH_COMMAND_TIMEOUT

        Returns:
            (exit_code, stdout, stderr) 三元组
            连接断开时返回 (-1, "", "SSH connection lost")
        """
        if timeout is None:
            timeout = get_env_int("SSH_COMMAND_TIMEOUT", 30)

        if not self._connected or self._client is None:
            self._logger.error("SSH 未连接，无法执行命令")
            return (-1, "", "SSH connection lost")

        self._logger.info(f"执行命令: {command[:100]}{'...' if len(command) > 100 else ''}")

        try:
            stdin, stdout, stderr = self._client.exec_command(command, timeout=timeout)
            channel = stdout.channel
            channel.settimeout(timeout)

            stdout_chunks, stderr_chunks, timed_out = self._read_channel(channel, timeout)
            exit_code = -1 if timed_out else self._read_exit_code(channel)

            stdout_str = "".join(stdout_chunks).strip()
            stderr_str = "".join(stderr_chunks).strip()
            if timed_out:
                stderr_str = f"命令执行超时 ({timeout}s)\n" + stderr_str

            self._logger.debug(f"命令执行完成: exit={exit_code}, stdout_len={len(stdout_str)}")
            return (exit_code, stdout_str, stderr_str)

        except paramiko.SSHException as e:
            self._logger.error(f"SSH session 异常: {e}")
            self._connected = False
            return (-1, "", f"SSH session error: {e}")
        except socket.timeout:
            self._logger.error(f"命令执行超时 ({timeout}s): {command[:80]}")
            return (-1, "", f"命令执行超时 ({timeout}s)")
        except Exception as e:
            self._logger.error(f"命令执行异常: {type(e).__name__}: {e}")
            return (-1, "", str(e))

    def execute_interactive(
        self,
        command: str,
        stdin_input: str = "",
        timeout: Optional[int] = None,
    ) -> Tuple[int, str, str]:
        """
        交互式执行命令 — 支持发送 stdin 输入，处理需要交互式响应的场景。

        典型场景：
          - sudo 需要密码: command="sudo -S systemctl restart nginx", stdin_input="password"
          - 需要确认的操作: command="apt install -y pkg", 或通过 stdin_input="y" 确认
          - passwd 修改密码: command="passwd user", stdin_input="old_pw\\nnew_pw\\nnew_pw"

        与 execute() 的区别：
          - execute() 是一次性执行，不发送任何 stdin
          - execute_interactive() 通过 stdin 管道向命令发送输入
          - 不使用 PTY（伪终端），避免命令等待终端信号而卡死

        Args:
            command: 待执行的命令
            stdin_input: 发送到命令标准输入的内容（多行用 \\n 分隔）
            timeout: 命令超时（秒），默认读取 SSH_COMMAND_TIMEOUT

        Returns:
            (exit_code, stdout, stderr) 三元组
        """
        if timeout is None:
            timeout = get_env_int("SSH_COMMAND_TIMEOUT", 30)

        if not self._connected or self._client is None:
            self._logger.error("SSH 未连接，无法执行命令")
            return (-1, "", "SSH connection lost")

        stdin_display = stdin_input[:80].replace("\n", "\\n") if stdin_input else "(无)"
        self._logger.info(
            f"交互式执行: {command[:80]}{'...' if len(command) > 80 else ''}, "
            f"stdin={stdin_display}"
        )

        channel = None
        try:
            transport = self._client.get_transport()
            if transport is None:
                self._connected = False
                return (-1, "", "SSH transport lost")

            channel = transport.open_session()
            channel.exec_command(command)
            channel.settimeout(timeout)

            if stdin_input:
                channel.sendall(stdin_input.encode("utf-8"))
            channel.shutdown_write()

            stdout_chunks, stderr_chunks, timed_out = self._read_channel(channel, timeout)
            exit_code = -1 if timed_out else self._read_exit_code(channel)

            stdout_str = "".join(stdout_chunks).strip()
            stderr_str = "".join(stderr_chunks).strip()
            if timed_out:
                stderr_str = f"命令执行超时 ({timeout}s)\n" + stderr_str

            self._logger.debug(
                f"交互式执行完成: exit={exit_code}, stdout_len={len(stdout_str)}"
            )
            return (exit_code, stdout_str, stderr_str)

        except paramiko.SSHException as e:
            self._logger.error(f"SSH session 异常 (interactive): {e}")
            self._connected = False
            return (-1, "", f"SSH session error: {e}")
        except Exception as e:
            self._logger.error(f"交互式执行异常: {type(e).__name__}: {e}")
            return (-1, "", str(e))
        finally:
            if channel:
                try:
                    channel.close()
                except Exception:
                    pass

    # =========================================================================
    # 连接检查
    # =========================================================================

    def is_connected(self) -> bool:
        """检查连接是否存活。"""
        if not self._connected or self._client is None:
            return False
        try:
            transport = self._client.get_transport()
            if transport is None or not transport.is_active():
                self._connected = False
                return False
            return True
        except Exception:
            self._connected = False
            return False

    # =========================================================================
    # 关闭连接
    # =========================================================================

    def close(self) -> None:
        """关闭 SSH 连接并释放资源。"""
        if self._client is not None:
            self._logger.info("正在关闭 SSH 连接...")
            self._cleanup_client()
            self._connected = False
            self._logger.info("SSH 连接已关闭")

    def _cleanup_client(self) -> None:
        """内部清理：关闭 transport 和 client。"""
        if self._client:
            try:
                transport = self._client.get_transport()
                if transport:
                    transport.close()
            except Exception:
                pass
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        self._connected = False

    # =========================================================================
    # Context Manager 支持
    # =========================================================================

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
