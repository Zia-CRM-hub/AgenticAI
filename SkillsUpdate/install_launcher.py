"""Register (or remove) the quizassistant:// link for the current Windows user (HKCU, no admin needed).

    python install_launcher.py             # register
    python install_launcher.py --uninstall
"""
import sys
import winreg
from pathlib import Path

KEY = r"Software\Classes\quizassistant"
HERE = Path(__file__).resolve().parent


def main():
    if "--uninstall" in sys.argv:
        for sub in (r"\shell\open\command", r"\shell\open", r"\shell", ""):
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, KEY + sub)
            except FileNotFoundError:
                pass
        print("Removed quizassistant:// link.")
        return
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    exe = pyw if pyw.exists() else py
    cmd = f'"{exe}" "{HERE / "launch_assistant.py"}" "%1"'
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY) as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "URL:Quiz Assistant")
        winreg.SetValueEx(k, "URL Protocol", 0, winreg.REG_SZ, "")
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY + r"\shell\open\command") as k:
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, cmd)
    print("Registered quizassistant:// ->", cmd)


if __name__ == "__main__":
    main()
