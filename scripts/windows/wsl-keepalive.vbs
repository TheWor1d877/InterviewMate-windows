' WSL 保活启动器：登录后隐藏窗口常驻一个 WSL 客户端连接，
' 防止 VM 因无客户端连接被 HCS 空闲挂起（挂起会导致 wslrelay 断链、Dify 不可达）。
' 本文件由 scripts/windows/install-keepalive.cmd 复制到 shell:startup 生效。
CreateObject("Wscript.Shell").Run "wsl.exe -d Ubuntu-24.04 -- /bin/sleep infinity", 0, False