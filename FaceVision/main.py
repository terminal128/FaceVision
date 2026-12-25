import os

os.environ["OPENBLAS_NUM_THREADS"] = "2"
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox


def main():
    try:
        from interface import FaceVision

        if getattr(sys, "frozen", False):
            folder = Path(sys.executable).parent
        else:
            folder = Path(__file__).parent
        if (folder / "portable.flag").exists():
            home = folder / "data"
        else:
            home = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "FaceVision" / "data"
        app = FaceVision(home)
        app.mainloop()
    except Exception as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("FaceVision", f"Не удалось запустить приложение.\n{error}")
        root.destroy()


if __name__ == "__main__":
    main()
