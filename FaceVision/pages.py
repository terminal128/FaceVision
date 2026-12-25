from functools import partial
from tkinter import filedialog
import customtkinter as ui
import numpy as np
import cv2
from graphics import panel, label, button, picture, font, menu_box, TEXT, MUTED, TINT, BG, HOVER
from database import write_json
from eigenfaces import SIZE, DEFAULT_LIMIT


def section(area, title, info):
    card = panel(area)
    card.pack(fill="x", pady=(0, 10))
    label(card, title, 17, TEXT, True).pack(anchor="w", padx=18, pady=(13, 4))
    label(card, info, 14, MUTED, wraplength=790).pack(anchor="w", padx=18, pady=(0, 12))
    return card


def demo(app):
    area = ui.CTkScrollableFrame(app.body, fg_color="transparent")
    area.pack(fill="both", expand=True)
    model = app.db.model
    face = app.last_face

    def strip(card, items):
        line = panel(card, "transparent")
        line.pack(anchor="w", padx=10, pady=(0, 12))
        for title, sample in items:
            tile = panel(line, "transparent")
            tile.pack(side="left", padx=9)
            label(tile, "", image=picture(sample, 84)).pack()
            label(tile, title, 12, MUTED).pack()

    step = section(
        area,
        "01    Подготовка лица",
        "Каскад Хаара предлагает рамку, YuNet проверяет её. Вырезаем лицо, переводим в оттенки серого, "
        "приводим к 100 × 100 пикселям и выравниваем яркость."
        if face
        else "Чтобы увидеть разбор, выберите лицо на фото или с камеры и нажмите «Разобрать результат».",
    )
    if face:
        face.recognize(model, app.db.people, app.cfg["limit"])
        items = [
            ("Оригинал", face.crop),
            ("Оттенки серого", cv2.cvtColor(face.crop, cv2.COLOR_BGR2GRAY)),
            ("100 × 100", face.sample),
        ]
        if model:
            diff = face.sample.flatten() - model.mean
            items.append(
                ("Разность", np.clip(diff.reshape(SIZE, SIZE) + 128, 0, 255).astype("uint8"))
            )
        strip(step, items)
    else:
        button(step, "К фотографии", partial(app.show, 1)).pack(anchor="w", padx=18, pady=(0, 15))
    if not model:
        step = section(
            area,
            "02    Обучение",
            "Нужны минимум два разных эталона. Измените базу, и модель обучится автоматически.",
        )
        button(step, "К базе лиц", partial(app.show, 2), True).pack(
            anchor="w", padx=18, pady=(0, 15)
        )
        return
    step = section(
        area,
        "02    Среднее лицо и главные компоненты",
        f"Снимков в базе — {len(model.labels)}. Вычитаем среднее лицо и применяем SVD. "
        f"Размер вектора уменьшился с 10 000 до {len(model.basis)}. "
        "Ниже показаны первые направления изменения яркости.",
    )
    items = [("Среднее", model.mean.reshape(SIZE, SIZE).astype("uint8"))]
    for i, row in enumerate(model.basis[:5]):
        view = cv2.normalize(row, None, 0, 255, cv2.NORM_MINMAX).reshape(SIZE, SIZE)
        items.append((f"Компонента {i + 1}", view.astype("uint8")))
    strip(step, items)
    if face:
        limit = app.cfg["limit"]
        nearest = int(face.distances.argmin())
        step = section(
            area,
            "03    Сравнение с эталонами",
            "Сравниваем проекции по евклидову расстоянию. Чем оно меньше, тем ближе эталон. "
            "Имя выводится, если и расстояние, и ошибка восстановления не превышают порог.",
        )
        label(step, "Результат  ·  " + face.name, 17, TEXT, True, wraplength=590).pack(
            anchor="w", padx=18
        )
        label(
            step,
            f"Минимум  {face.distances[nearest]:.1f}     /     Ошибка  {face.residual:.1f}     /     Порог  {limit}",
            14,
            TEXT,
            True,
        ).pack(anchor="w", padx=18, pady=(4, 10))
        for i in np.argsort(face.distances):
            key = model.labels[i]
            row = panel(step, TINT if i == nearest else "transparent")
            row.pack(fill="x", padx=13, pady=2)
            label(row, "", image=picture(app.db.entries[i][2], 40)).pack(
                side="left", padx=10, pady=4
            )
            label(row, f"{app.db.people[key]}   ·   № {i + 1}").pack(side="left", padx=4)
            label(row, f"{face.distances[i]:.1f}", 14, TEXT, True).pack(side="right", padx=16)


def options(app):
    area = ui.CTkScrollableFrame(app.body, fg_color="transparent")
    area.pack(fill="both", expand=True)
    card = section(
        area,
        "Номер камеры",
        "Встроенная камера обычно имеет номер 0. Для другой камеры выберите следующий номер.",
    )

    def set_camera(value):
        app.cfg["camera"] = int(value)
        write_json(app.settings, app.cfg)

    menu = menu_box(card, [str(i) for i in range(10)], set_camera)
    menu.set(str(app.cfg["camera"]))
    menu.pack(anchor="w", padx=18, pady=(0, 17))
    card = section(
        area,
        "Порог распознавания",
        "Меньший порог чаще даёт ответ «Неизвестный». Больший повышает риск чужого имени. "
        "Подберите значение по новым снимкам знакомых и незнакомых людей.",
    )
    line = panel(card, "transparent")
    line.pack(fill="x", padx=18, pady=(0, 15))
    value = label(line, str(app.cfg["limit"]), 16, TEXT, True, width=52)
    value.pack(side="left")

    def update(number):
        app.cfg["limit"] = round(number)
        value.configure(text=str(app.cfg["limit"]))

    slider = ui.CTkSlider(
        line,
        from_=500,
        to=7000,
        number_of_steps=130,
        command=update,
        fg_color=TINT,
        progress_color=TEXT,
        button_color=TEXT,
        button_hover_color="#808080",
    )
    slider.set(app.cfg["limit"])
    slider.pack(side="left", fill="x", expand=True, padx=10)

    def save_limit(event):
        write_json(app.settings, app.cfg)

    slider.bind("<ButtonRelease-1>", save_limit)

    def reset():
        slider.set(DEFAULT_LIMIT)
        update(DEFAULT_LIMIT)
        write_json(app.settings, app.cfg)

    button(line, "Сбросить", reset, width=109).pack(side="right")
    card = section(
        area,
        "Пол и возраст",
        "Приблизительные оценки модели Intel могут быть ошибочными. На распознавание личности они не влияют. "
        "Для замены подходит совместимая ONNX-модель с входом BGR 62 × 62 и выходами age и gender.",
    )

    def change(path, enabled=True):
        app.cfg.update(path=path, attributes=enabled)
        app.load_attributes()
        write_json(app.settings, app.cfg)
        app.show(4)

    def toggle_attributes():
        change(app.cfg["path"], bool(switch.get()))

    switch = ui.CTkSwitch(
        card,
        text="Показывать оценки",
        font=font(),
        text_color=TEXT,
        progress_color=TEXT,
        button_color=BG,
        button_hover_color=MUTED,
        fg_color=HOVER,
        command=toggle_attributes,
    )
    if app.attr:
        switch.select()
    switch.pack(anchor="w", padx=18, pady=4)
    label(
        card,
        app.cfg["path"] or "Встроенная модель Intel · age-gender-recognition-retail-0013",
        13,
        MUTED,
        wraplength=610,
    ).pack(anchor="w", padx=18, pady=6)

    def browse():
        path = filedialog.askopenfilename(filetypes=[("ONNX", "*.onnx")])
        if path:
            change(path)

    line = panel(card, "transparent")
    line.pack(fill="x", padx=18, pady=(0, 16))
    button(line, "Выбрать ONNX", browse).pack(side="left")
    button(line, "Вернуть встроенную", partial(change, ""), width=181).pack(side="left", padx=10)
    section(
        area,
        "FaceVision   ·   Лев Иванаев",
        "Эталоны, настройки и модель хранятся на этом компьютере. "
        "Кадры не записываются без команды пользователя. Папка данных — " + str(app.db.home),
    )
