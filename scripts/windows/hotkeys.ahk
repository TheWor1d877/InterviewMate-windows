; InterviewMate 全局热键（AutoHotkey v2）
;
; F7 截图并立即提交；F8 按住说话：按下开始录音，松开停止并提交最终文本；
; F9 进出项目模式（进入只预加载两路 ASR，不开流）；F10 项目模式下开始/结束采集；
; F11 项目模式下发送对话日志的最后一句。六个动作都通过
;   python -m app.hotkey_client voice-start
;   python -m app.hotkey_client voice-stop
;   python -m app.hotkey_client screenshot
;   python -m app.hotkey_client project-mode-toggle
;   python -m app.hotkey_client project-mic-toggle
;   python -m app.hotkey_client project-send-question
; 通知正在运行的主进程。hotkey_client 是轻量入口（只导入进程通信模块，
; 进程启动约 0.2 秒），不用 app.cli——它顶层连带整条应用链，进程启动
; 实测约 1.9 秒，是热键迟钝的根因。主进程不在时客户端输出 E_SOCKET
; 并返回非 0，不影响输入。
; 上下文视图不占热键，改由界面按钮进入。
;
; 用法：安装 AutoHotkey v2 后双击本脚本即可常驻；interviewmate.cmd start
; 会自动尝试拉起。热键全局无条件注册：AHK 在跑时界面会短路自己的截图
; 绑定（F8/F9/F10/F11 不在界面绑定），同一次按键只走 socket 一条路；
; 终端在前台也由本脚本处理，否则「界面短路 + AHK 前台不接管」会变成
; 两边都不响应。

#Requires AutoHotkey v2.0
#SingleInstance Force
; 连按同一个热键时不重入，避免叠加两次调用
#MaxThreadsPerHotkey 1

; 脚本位于 <仓库根>\scripts\windows，向上两级得到仓库根
RepoRoot := A_ScriptDir "\..\.."

; 只用仓库内的 venv 解释器，不回退 PATH 里的裸 python
PythonExe := RepoRoot "\.venv\Scripts\python.exe"
if !FileExist(PythonExe) {
    TrayTip("Python executable not found: " . PythonExe, "InterviewMate")
    ExitApp(1)
}

; 上一次已经提示过的失败。同一失败只提示一次。
; Run 异步启动拿不到退出码，只有进程启动本身失败（解释器缺失、路径
; 不对等）会进这里；动作执行失败由主进程日志与状态栏体现。
LastNotifiedFailure := ""

RunHotkey(action) {
    global PythonExe, RepoRoot, LastNotifiedFailure
    ; 与 interviewmate.cmd 保持一致：从仓库根执行，PYTHONPATH 指向仓库根
    EnvSet("PYTHONPATH", RepoRoot)
    try {
        ; Run 异步启动，不等待进程退出：热键线程立即返回，按键零阻塞。
        ; 历史实现用 RunWait 同步等 CLI（app.cli 进程约 1.9 秒），热键线程
        ; 被卡住导致后续按键堆积丢失，就是「所有按键都迟钝」的根因。
        Run('"' . PythonExe . '" -m app.hotkey_client ' . action, RepoRoot, "Hide")
    } catch as err {
        NotifyFailureOnce("hotkey failed: " . err.Message)
    }
}

; 同一个失败只提示一次。启动期的「Python 可执行文件缺失」不走这里，
; 仍然每次启动都会提示，见脚本顶部。
NotifyFailureOnce(message) {
    global LastNotifiedFailure
    if (message = LastNotifiedFailure)
        return
    LastNotifiedFailure := message
    TrayTip("InterviewMate " . message, "InterviewMate")
}

; 全局无条件注册。界面在 AHK 可用时（mark_global_hotkeys_active）会短路
; 自己的截图绑定，因此不会重复处理；终端在前台时也必须由本脚本接管。
;
; 每个热键的线程体都是「发动作 + KeyWait 等物理松开」：Run 异步启动后
; 线程立即走到 KeyWait 并阻塞到松开，线程槽被占住，按住期间键盘自动
; 重复触发的 down 事件因 #MaxThreadsPerHotkey 1 被丢弃，不会连发动作。
;
; F8 按住说话：按下发 voice-start，松开发 voice-stop。
; 按住期间键盘自动重复的 down 事件同样被上面的机制挡住，不会连发
; voice-start；松开由独立的 F8 up 热键接住（down 与 up 是两个热键，
; 各有自己的线程槽），发出 voice-stop。这对动作只管普通模式的按住
; 说话；项目模式的采集由 F10 的 project-mic-toggle 启停，两套动作
; 互不顶替。
; F7 截图、F9 进出项目模式、F10 启停采集、F11 发送最后一句，
; 都是按一下触发一次。
F7::
{
    RunHotkey("screenshot")
    KeyWait "F7"
}
F8::
{
    RunHotkey("voice-start")
    KeyWait "F8"
}
F8 up::RunHotkey("voice-stop")
F9::
{
    RunHotkey("project-mode-toggle")
    KeyWait "F9"
}
F10::
{
    RunHotkey("project-mic-toggle")
    KeyWait "F10"
}
F11::
{
    RunHotkey("project-send-question")
    KeyWait "F11"
}