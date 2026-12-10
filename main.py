import io
import cv2
import io
import cv2
import numpy as np
import pypdfium2 as pdfium
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageColor, ImageOps
from rembg import new_session, remove

app = FastAPI()
print("WORKSHEET APP - VERSION 5 LOADED")
session = None  # AI model, loaded on first use


def find_pictures(page):
    """Find solid pictures, ignoring borders, tables and text."""
    gray = np.array(page.convert("L"))
    mask = (gray < 240).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    shapes, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for shape in shapes:
        x, y, w, h = cv2.boundingRect(shape)
        big = w >= page.width * 0.1 and h >= page.height * 0.07
        if big and (mask[y:y+h, x:x+w] > 0).mean() > 0.6:
            boxes.append((x, y, w, h))
    return boxes


def recolor_page(page, boxes, page_color, text_color):
    """Colour the paper and the black or grey text."""
    bg = np.array(ImageColor.getrgb(page_color), dtype=float)
    ink = np.array(ImageColor.getrgb(text_color), dtype=float)
    arr = np.array(page).astype(float)

    gray = arr.mean(axis=2)
    text = (arr.max(axis=2) - arr.min(axis=2) < 40) & (gray < 220)
    strength = ((255 - gray[text]) / 255)[:, None]

    result = arr * bg / 255
    result[text] = bg * (1 - strength) + ink * strength
    for x, y, w, h in boxes:
        result[y:y+h, x:x+w] = arr[y:y+h, x:x+w]
    return Image.fromarray(result.astype(np.uint8))


def edit_page(page, background, page_color, text_color):
    global session
    boxes = find_pictures(page)
    result = recolor_page(page, boxes, page_color, text_color)
    for x, y, w, h in boxes:
        session = session or new_session("isnet-general-use")
        picture = page.crop((x, y, x + w, y + h))
        new = Image.new("RGBA", picture.size, background)
        new.alpha_composite(remove(picture, session=session))
        result.paste(new.convert("RGB"), (x, y))
    return result


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/edit")
def edit(file: UploadFile = File(...), background: str = Form("#ffffff"),
         text_color: str = Form("#000000"), order: str = Form(""),
         page_color: str = Form("#ffffff")):
    data = file.file.read()
    try:
        if file.filename.lower().endswith(".pdf"):
            pages = [p.render(scale=200/72).to_pil().convert("RGB")
                     for p in pdfium.PdfDocument(data)]
        else:
            image = Image.open(io.BytesIO(data))
            pages = [ImageOps.exif_transpose(image).convert("RGB")]
    except Exception:
        raise HTTPException(400, "Upload a PDF, PNG or JPG file.")

    if order.strip():
        try:
            numbers = [int(n) for n in order.split(",")]
        except ValueError:
            numbers = []
        if sorted(numbers) != list(range(1, len(pages) + 1)):
            raise HTTPException(400, f"List each page from 1 to {len(pages)} once.")
        pages = [pages[n - 1] for n in numbers]

    done = [edit_page(p, background, page_color, text_color) for p in pages]
    output = io.BytesIO()
    done[0].save(output, "PDF", save_all=True, append_images=done[1:],
                 resolution=200, quality=95)
    return Response(output.getvalue(), media_type="application/pdf")