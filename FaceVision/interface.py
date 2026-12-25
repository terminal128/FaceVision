import json
from functools import partial
import time
import tkinter as tk
from tkinter import filedialog, messagebox
import customtkinter as ui
import cv2
from PIL import ImageTk

from graphics import (
    BG,
    PANEL,
    TINT,
    TEXT,
    MUTED,
    HOVER,
    font,
    panel,
    label,
    button,
    menu_box,
    picture,
    annotate,
)
from pages import demo, options
from database import Database, write_json
from detector import ASSETS, Detector, read_image
from eigenfaces import DEFAULT_LIMIT
from age_gender import AgeGender
from camera import Camera

PAGES = ["Веб-камера", "Фотография", "База лиц", "Демонстрация", "Настройки"]


TYPES = [("Изображения", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff")]
ICON = str(ASSETS / "facevision.ico")


def empty(parent):
    for child in parent.winfo_children():
        child.destroy()


def short(name, n=20):
    return name if len(name) <= n else name[: n - 1] + "…"


class FaceVision(ui.CTk):
    def __init__(self, home):
        super().__init__()
        self.title("FaceVision")
        self.db = Database(home)
        self.settings = home / "settings.json"
        defaults = dict(theme="Dark", camera=0, limit=DEFAULT_LIMIT, attributes=True, path="")
        try:
            cfg = json.loads(self.settings.read_text("utf-8"))
            for k, v in defaults.items():
                if type(cfg.get(k)) is type(v):
                    defaults[k] = cfg[k]
        except (OSError, ValueError, AttributeError):
            pass
        self.cfg = defaults
        self.cfg["limit"] = max(500, min(7000, self.cfg["limit"]))
        self.cfg["camera"] = max(0, min(9, self.cfg["camera"]))
        ui.set_appearance_mode(self.cfg["theme"])
        scale = min(
            1.0,
            self.winfo_screenwidth() / 1110 / self._get_window_scaling(),
            self.winfo_screenheight() / 785 / self._get_window_scaling(),
        )
        ui.set_widget_scaling(scale)
        ui.set_window_scaling(scale)
        self.geometry("1080x700")
        self.minsize(975, 620)
        self.configure(fg_color=BG)
        self.after(350, self.iconbitmap, ICON)
        self.detector = Detector()
        self.attr = None
        self.load_attributes()
        self.camera = None
        self.frame, self.faces, self.selected = None, [], 0
        self.series = None
        self.page = -1
        self.image_state = (None, [], 0)
        self.last_face = None
        self.protocol("WM_DELETE_WINDOW", self.close)
        top = ui.CTkFrame(self, fg_color=PANEL, corner_radius=0)
        top.pack(fill="x")
        label(top, "FaceVision", 18, TEXT, True).pack(side="left", padx=(18, 24))
        self.nav = ui.CTkSegmentedButton(
            top,
            values=PAGES,
            font=font(14),
            height=36,
            corner_radius=0,
            border_width=0,
            fg_color=PANEL,
            text_color=TEXT,
            selected_color=HOVER,
            selected_hover_color=HOVER,
            unselected_color=PANEL,
            unselected_hover_color=TINT,
            command=self.select_page,
        )
        self.nav.pack(side="left", padx=8, pady=8, fill="x", expand=True)
        self.theme_button = button(top, "", self.theme, width=130)
        self.theme_button.pack(side="right", padx=16)
        self.theme_text()
        footer = panel(self, "transparent")
        footer.pack(side="bottom", fill="x", padx=18, pady=(0, 8))
        self.stats = label(footer, "", 13, MUTED)
        self.stats.pack(side="left")
        self.status = label(footer, "", 13, MUTED)
        self.status.pack(side="right")
        self.body = panel(self, "transparent")
        self.body.pack(fill="both", expand=True, padx=16, pady=14)
        self.show(0)
        self.after(40, self.poll)

    def report_callback_exception(self, kind, value, tb):
        messagebox.showerror("FaceVision", str(value) or kind.__name__, parent=self)

    def load_attributes(self):
        self.attr = None
        if self.cfg["attributes"]:
            try:
                self.attr = AgeGender(self.cfg["path"])
            except Exception:
                self.cfg["attributes"] = False
                messagebox.showwarning(
                    "Оценка отключена",
                    "Не удалось открыть модель пола и возраста. Проверьте путь в настройках.",
                    parent=self,
                )

    def close(self):
        self.stop()
        self.destroy()

    def theme_text(self):
        self.theme_button.configure(
            text="Светлая тема" if self.cfg["theme"] == "Dark" else "Тёмная тема"
        )

    def theme(self):
        self.cfg["theme"] = "Light" if self.cfg["theme"] == "Dark" else "Dark"
        ui.set_appearance_mode(self.cfg["theme"])
        self.theme_text()
        if self.page in (0, 1):
            self.draw()
        write_json(self.settings, self.cfg)

    def refresh_stats(self):
        self.stats.configure(
            text=f"Людей  {len(self.db.people)}   ·   Снимков  {len(self.db.entries)}"
            + (f"\nПовреждено  {self.db.broken}" if self.db.broken else "")
        )
        self.status.configure(
            text="Модель обучена" if self.db.model else "Для обучения нужны эталоны"
        )

    def select_page(self, name):
        self.show(PAGES.index(name))

    def show(self, page):
        if self.page == 1:
            self.image_state = self.frame, self.faces, self.selected
        if self.page in (0, 1) and self.faces:
            self.last_face = self.faces[self.selected]
        self.stop()
        self.page = page
        empty(self.body)
        self.nav.set(PAGES[page])
        self.refresh_stats()
        if page in (0, 1):
            self.viewer()
        elif page == 2:
            self.library()
        elif page == 3:
            demo(self)
        else:
            options(self)

    def viewer(self):
        self.frame, self.faces, self.selected = (
            (None, [], 0) if self.page == 0 else self.image_state
        )
        self.latest_drawn = None
        self.last_list = None
        self.rate = 0
        bar = panel(self.body, "transparent")
        bar.pack(side="bottom", fill="x", pady=(14, 2))
        if self.page == 0:
            self.toggle = button(bar, "Запустить камеру", self.start, True, width=179)
            self.toggle.pack(side="left")
            self.capture = button(bar, "Серия из 10 снимков", self.begin_series, width=180)
            self.capture.pack(side="left", padx=9)
        else:
            button(bar, "Открыть фото", self.open_photo, True, width=157).pack(side="left")
        self.export = button(bar, "Сохранить кадр", self.save_image, width=146)
        self.export.pack(side="left", padx=(0 if self.page == 0 else 10, 0))
        self.hint = label(bar, "", 13, MUTED)
        self.hint.pack(side="right")
        self.side = side = panel(self.body, width=231)

        side.pack_propagate(False)
        self.count = label(side, "", 17, TEXT, True)
        self.count.pack(anchor="w", padx=16, pady=(17, 6))
        self.info = label(side, "", 13, MUTED, wraplength=196)
        self.info.pack(anchor="w", padx=16, pady=(0, 10))
        self.explain = button(side, "Разобрать результат", partial(self.show, 3))
        self.explain.pack(side="bottom", fill="x", padx=13, pady=(0, 13))
        self.add = button(side, "Добавить в базу", self.enroll, True)
        self.add.pack(side="bottom", fill="x", padx=13, pady=9)
        self.results = ui.CTkScrollableFrame(
            side, fg_color="transparent", scrollbar_button_color=TINT
        )
        self.results.pack(fill="both", expand=True, padx=6)
        self.stage = panel(self.body, PANEL)
        self.stage.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(self.stage, bg="#191919", highlightthickness=0, width=1, height=1)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.pick)
        self.recheck()
        self.update_results()

    def recheck(self):
        for face in self.faces:
            face.recognize(self.db.model, self.db.people, self.cfg["limit"])
        if self.page == 1:
            for face in self.faces:
                face.attributes = self.attr.estimate(face.crop) if self.attr else ""

    def draw(self, event=None):
        if self.page not in (0, 1):
            return
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        if min(w, h) < 5:
            return
        theme_index = 0 if self.cfg["theme"] == "Light" else 1
        c.configure(bg=PANEL[theme_index])
        c.delete("all")
        if self.frame is None:
            x, y = w // 2, h // 2
            if self.camera:
                caption = "Подключение…"
            elif self.page == 0:
                caption = "Камера выключена"
            else:
                caption = "Выберите фотографию"
            ink = MUTED[theme_index]
            c.create_text(x, y, text=caption, fill=ink, font=("Segoe UI", -16))
        else:
            image, self.zoom = annotate(self.frame, self.faces, w, h, self.selected)
            self.origin = ((w - image.width) // 2, (h - image.height) // 2)
            self.preview = ImageTk.PhotoImage(image)
            c.create_image(*self.origin, image=self.preview, anchor="nw")

    def pick(self, event):
        if self.frame is None or not hasattr(self, "origin"):
            return
        for i, face in enumerate(self.faces):
            x, y, w, h = face.box
            if (
                x <= (event.x - self.origin[0]) / self.zoom <= x + w
                and y <= (event.y - self.origin[1]) / self.zoom <= y + h
            ):
                self.choose(i)
                break

    def choose(self, i):
        if i < len(self.faces):
            self.selected = i
            self.update_results()

    def update_results(self):
        self.draw()
        count = len(self.faces)
        if self.page == 0:
            self.capture.configure(
                state="normal" if self.camera and self.series is None else "disabled"
            )
        self.export.configure(state="normal" if self.frame is not None else "disabled")
        self.hint.configure(
            text=f"{self.rate:.0f} кадр/с"
            if self.camera and self.rate
            else (
                "Стоп-кадр" if self.page == 0 and self.frame is not None and not self.camera else ""
            )
        )
        if self.series is not None:
            self.hint.configure(
                text=f"Снято {len(self.series)} / 10" if count == 1 else "Нужно одно лицо"
            )
        key = (
            tuple(f.name for f in self.faces),
            self.selected,
            self.frame is None,
            bool(self.camera),
            self.series is None,
        )
        if key != self.last_list:
            self.last_list = key
            if self.frame is not None and not self.side.winfo_manager():
                self.side.pack(side="right", fill="y", padx=(12, 0), before=self.stage)
            elif self.frame is None:
                self.side.pack_forget()
            self.count.configure(text=f"Найдено лиц  ·  {count}")
            if self.series is not None:
                subtitle = "В кадре нужен один человек. Слегка меняйте положение головы."
            elif not count:
                subtitle = (
                    "Лиц не обнаружено"
                    if self.frame is not None
                    else "Здесь появятся результаты анализа."
                )
            elif not self.db.model:
                subtitle = "Для обучения сохраните минимум два разных снимка."
            else:
                subtitle = "Выберите рамку или имя." if count > 1 else "Результат сравнения с базой"
            self.info.configure(text=subtitle)
            for item in (self.add, self.explain):
                item.configure(state="normal" if count and self.series is None else "disabled")
            empty(self.results)
            self.rows = []
            for i, face in enumerate(self.faces):
                row = ui.CTkButton(
                    self.results,
                    text="",
                    height=54,
                    anchor="w",
                    font=font(13, True),
                    text_color=TEXT,
                    fg_color=HOVER if i == self.selected else TINT,
                    border_width=1 if i == self.selected else 0,
                    border_color=TEXT,
                    hover_color=HOVER,
                    command=partial(self.choose, i),
                )
                row.pack(fill="x", pady=4)
                self.rows.append(row)
        for i, (row, face) in enumerate(zip(self.rows, self.faces)):
            detail = face.attributes or ("Эталон найден" if face.person else "Нет совпадения")
            row.configure(text=f"{i + 1}. {short(face.name, 17)}\n{detail}")

    def open_photo(self):
        path = filedialog.askopenfilename(filetypes=TYPES)
        if path:
            self.display(read_image(path))

    def display(self, frame):
        faces = self.detector.find(frame)
        self.frame, self.faces, self.selected = frame, faces, 0
        self.recheck()
        self.update_results()

    def save_image(self):
        image, _ = annotate(self.frame, self.faces, self.frame.shape[1], self.frame.shape[0])
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            image.save(path)

    def start(self):
        if self.camera:
            self.stop()
            self.update_results()
            return
        self.frame, self.faces, self.selected = None, [], 0
        self.rate = 0
        self.camera = Camera(self.cfg["camera"], self.cfg["attributes"], self.cfg["path"])
        self.toggle.configure(text="Остановить")
        self.update_results()

    def stop(self):
        if self.camera:
            self.camera.stop.set()
            self.camera = None
            self.toggle.configure(text="Запустить камеру")
        self.series = None

    def begin_series(self):
        self.series = []
        self.next_shot = time.monotonic() + 0.5
        self.update_results()

    def poll(self):
        try:
            if not self.camera:
                return
            if self.camera.error:
                error = self.camera.error
                self.stop()
                self.update_results()
                messagebox.showerror("Веб-камера", error, parent=self)
                return
            packet = self.camera.latest
            if packet is None or packet is self.latest_drawn:
                return
            self.latest_drawn = packet
            self.frame, self.faces, fps = packet
            if self.rate:
                self.rate = 0.8 * self.rate + 0.2 * fps
            else:
                self.rate = fps
            self.selected = min(self.selected, max(0, len(self.faces) - 1))
            self.recheck()
            if (
                self.series is not None
                and time.monotonic() >= self.next_shot
                and len(self.faces) == 1
            ):
                self.series.append(self.faces[0])
                self.next_shot = time.monotonic() + 0.48
                if len(self.series) == 10:
                    shots = self.series
                    self.stop()
                    self.update_results()
                    self.editor(shots)
                    return
            self.update_results()
        finally:
            self.after(33, self.poll)

    def enroll(self):
        shots = [self.faces[self.selected]]
        self.stop()
        self.update_results()
        self.editor(shots)

    def library(self):
        actions = panel(self.body, "transparent")
        actions.pack(fill="x", pady=(0, 12))
        button(actions, "+  Из фотографий", self.import_files, True, width=179).pack(side="left")
        button(actions, "Снять с камеры", partial(self.show, 0)).pack(side="left", padx=10)
        label(actions, "Обучение автоматическое", 13, MUTED).pack(side="right")
        grid = ui.CTkScrollableFrame(self.body, fg_color="transparent")
        grid.pack(fill="both", expand=True)
        for i in range(3):
            grid.columnconfigure(i, weight=1, uniform="tile")
        if not self.db.people:
            card = panel(grid)
            card.grid(row=0, column=0, columnspan=3, sticky="ew", pady=8)
            label(card, "Добавьте первого человека", 20, TEXT, True).pack(pady=(49, 15))
            label(
                card,
                "Выберите несколько фотографий одного человека или снимите серию\nна веб-камеру. Для начала рекомендуем 10–15 разных снимков.",
                15,
                MUTED,
            ).pack(pady=(0, 23))
            label(card, "Сохраняйте снимки только с согласия участника.", 13, TEXT, True).pack(
                pady=(0, 48)
            )
        for i, (key, name) in enumerate(self.db.people.items()):
            samples = []
            for person_id, path, sample in self.db.entries:
                if person_id == key:
                    samples.append(sample)
            tile = panel(grid)
            tile.grid(row=i // 3, column=i % 3, sticky="nsew", padx=5, pady=5)
            thumbnail = picture(samples[0], 95) if samples else None
            label(tile, "", image=thumbnail).pack(pady=(20, 8))
            label(tile, short(name, 17), 16, TEXT, True).pack()
            label(tile, f"Снимков  ·  {len(samples)}", 13, MUTED).pack(pady=(2, 10))
            button(tile, "Изменить", partial(self.editor, [], key)).pack(
                fill="x", padx=15, pady=(0, 15)
            )

    def import_files(self):
        paths = filedialog.askopenfilenames(title="Снимки одного человека", filetypes=TYPES)
        if not paths:
            return []
        shots = []
        for path in paths:
            try:
                found = self.detector.find(read_image(path))
                if len(found) == 1:
                    shots.append(found[0])
            except (OSError, ValueError, cv2.error):
                continue
        if len(shots) != len(paths):
            messagebox.showinfo(
                "Импорт",
                f"Пропущено файлов: {len(paths) - len(shots)}. "
                "Нужно одно лицо на снимке. Для группового фото выберите рамку на вкладке «Фотография».",
                parent=self.grab_current() or self,
            )
        if shots:
            self.editor(shots)

    def editor(self, shots, key=None):
        win = ui.CTkToplevel(self)
        win.title("Эталоны лица")
        win.geometry("550x550")
        win.transient(self)
        win.configure(fg_color=BG)
        win.after(300, win.iconbitmap, ICON)
        win.grab_set()
        label(win, "Карточка человека" if key else "Добавление в базу", 23, TEXT, True).pack(
            anchor="w", padx=24, pady=(18, 10)
        )
        name = ui.CTkEntry(
            win,
            fg_color=PANEL,
            text_color=TEXT,
            border_color=MUTED,
            corner_radius=2,
            height=39,
            font=font(),
            placeholder_text="Имя и фамилия",
        )
        lookup = {}
        for person_id, person_name in self.db.people.items():
            lookup[person_name] = person_id

        def choose(value):
            name.configure(state="normal")
            name.delete(0, "end")
            if value in lookup:
                name.insert(0, value)
                name.configure(state="disabled")

        if key:
            name.insert(0, self.db.people[key])
        elif lookup:
            menu = menu_box(win, ["+ Новый человек"] + list(lookup), choose)
            menu.pack(fill="x", padx=24, pady=(0, 7))
        name.pack(fill="x", padx=24)
        label(win, "Нажмите на снимок, чтобы исключить его из базы.", 13, MUTED).pack(
            anchor="w", padx=24, pady=10
        )
        bar = panel(win, "transparent")
        bar.pack(side="bottom", fill="x", padx=22, pady=(4, 19))
        label(
            win, "Сохраняйте эталоны с согласия человека. Данные останутся на этом ПК.", 12, MUTED
        ).pack(side="bottom", pady=7)
        gallery = ui.CTkScrollableFrame(win, fg_color=PANEL)
        gallery.pack(fill="both", expand=True, padx=22)

        def remove(person, path=None):
            if not messagebox.askyesno(
                "Удаление",
                "Удалить снимок из базы?" if path else "Удалить человека и все его снимки?",
                parent=win,
            ):
                return
            self.db.remove(person, path)
            win.destroy()
            self.show(self.page)
            if path and person in self.db.people:
                self.editor([], person)

        def skip(face):
            for index, shot in enumerate(shots):
                if shot is face:
                    shots.pop(index)
                    break
            render()

        def render():
            empty(gallery)
            thumbs = []
            for person_id, path, sample in self.db.entries:
                if person_id == key:
                    command = partial(remove, key, path)
                    thumbs.append((sample, command))
            for face in shots:
                command = partial(skip, face)
                thumbs.append((face.crop, command))
            for i, (sample, command) in enumerate(thumbs):
                ui.CTkButton(
                    gallery,
                    text="",
                    image=picture(sample, 78),
                    width=86,
                    height=86,
                    fg_color=TINT,
                    hover_color="#808080",
                    command=command,
                ).grid(row=i // 5, column=i % 5, padx=3, pady=4)

        def commit():
            person = key
            if not key and lookup:
                person = lookup.get(menu.get())
            if not key and not shots:
                messagebox.showinfo("Снимки", "Не осталось снимков для добавления.", parent=win)
                return
            try:
                samples = []
                for face in shots:
                    samples.append(face.sample)
                self.db.save(name.get(), samples, person)
            except ValueError as error:
                messagebox.showwarning("Проверьте данные", str(error), parent=win)
                return
            win.destroy()
            if self.page in (0, 1):
                self.refresh_stats()
                self.recheck()
                self.last_list = None
                self.update_results()
            else:
                self.show(self.page)

        render()
        button(bar, "Сохранить", commit, True, width=133).pack(side="right")
        button(bar, "Отмена", win.destroy, width=99).pack(side="right", padx=9)
        if key:
            button(bar, "Удалить человека", partial(remove, key), width=168).pack(side="left")
        name.focus_set()
