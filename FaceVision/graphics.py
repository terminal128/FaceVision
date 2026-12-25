import os
from functools import lru_cache
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2
import customtkinter as ui


BG = ("#F2F2F2", "#111111")
PANEL = ("white", "#1C1C1C")
TINT = ("#E7E7E7", "#303030")
TEXT = ("#101010", "#F5F5F5")
MUTED = ("#555555", "#BEBEBE")
HOVER = ("#D6D6D6", "#444444")


def font(size=14, bold=False):
    return ui.CTkFont("Segoe UI", size, weight="bold" if bold else "normal")


def panel(parent, color=PANEL, **kw):
    return ui.CTkFrame(parent, fg_color=color, corner_radius=0, **kw)


def label(parent, text, size=14, color=TEXT, bold=False, **kw):
    return ui.CTkLabel(
        parent,
        text=text,
        font=font(size, bold),
        text_color=color,
        justify="left",
        anchor="w",
        height=22,
        **kw,
    )


def button(parent, text, command, primary=False, **kw):
    return ui.CTkButton(
        parent,
        text=text,
        command=command,
        font=font(14),
        height=34,
        corner_radius=2,
        fg_color=TEXT if primary else TINT,
        text_color=PANEL if primary else TEXT,
        hover_color=("#353535", "#DDDDDD") if primary else HOVER,
        text_color_disabled=MUTED,
        **kw,
    )


def menu_box(parent, values, command):
    return ui.CTkOptionMenu(
        parent,
        values=values,
        command=command,
        font=font(),
        height=34,
        fg_color=TINT,
        button_color=TINT,
        button_hover_color=HOVER,
        text_color=TEXT,
        dropdown_fg_color=PANEL,
        dropdown_text_color=TEXT,
        dropdown_hover_color=HOVER,
        corner_radius=2,
    )


def picture(array, size):
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(array)
    return ui.CTkImage(light_image=image, dark_image=image, size=(size, size))


@lru_cache(maxsize=32)
def face_font(size):
    return ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts" / "segoeuib.ttf"), size)


def annotate(frame, faces, width, height, selected=-1):
    scale = min(width / frame.shape[1], height / frame.shape[0])
    new_width = max(1, round(frame.shape[1] * scale))
    new_height = max(1, round(frame.shape[0] * scale))
    new_size = (new_width, new_height)
    image = Image.fromarray(cv2.cvtColor(cv2.resize(frame, new_size), cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(image)
    size = min(54, max(14, round(image.width / 52)))
    font = face_font(size)
    for i, face in enumerate(faces):
        x, y, w, h = [round(v * scale) for v in face.box]
        thickness = max(2, size // 6)
        if i == selected and len(faces) > 1:
            thickness += 2
        pen.rectangle((x - 1, y - 1, x + w + 1, y + h + 1), outline="black", width=thickness + 2)
        pen.rectangle((x, y, x + w, y + h), outline="white", width=thickness)
        caption = face.name
        if len(faces) > 1:
            caption = f"{i + 1}. " + caption
        if face.attributes:
            caption += "   " + face.attributes
        while len(caption) > 2 and font.getlength(caption) > image.width - 20:
            caption = caption[:-2] + "…"
        length = int(font.getlength(caption)) + 14
        left = max(0, min(x, image.width - length))
        if y > size + 12:
            top = y - size - 12
        else:
            top = min(y + h, image.height - size - 12)
        pen.rectangle((left, top, left + length, top + size + 11), fill="black")
        pen.text((left + 7, top + 3), caption, font=font, fill="white")
    return image, scale
