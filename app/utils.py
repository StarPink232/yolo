from PyQt6.QtGui import QImage, QPixmap, QPainter, QPen, QFont
from PyQt6.QtCore import QRectF, QRect, Qt
import numpy as np

def qimage_to_numpy_rgb(qimg: QImage) -> np.ndarray:
    if qimg.format() != QImage.Format.Format_RGB888:
        qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
    width = qimg.width()
    height = qimg.height()
    ptr = qimg.bits()
    ptr.setsize(qimg.sizeInBytes())
    arr = np.frombuffer(ptr, np.uint8).reshape((height, width, 3))
    return arr  # RGB


def numpy_rgb_to_qimage(arr: np.ndarray) -> QImage:
    h, w, ch = arr.shape
    assert ch == 3
    return QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888)


def draw_detections_on_qpixmap(pix: QPixmap, boxes, names) -> QPixmap:
    from PyQt6.QtGui import QColor
    p = QPainter(pix)
    pen = QPen(QColor(255, 80, 80))
    pen.setWidth(2)
    p.setPen(pen)
    font = QFont(); font.setPointSize(9); p.setFont(font)
    for b in boxes:
        x1, y1, x2, y2 = b['xyxy']
        rect = QRectF(float(x1), float(y1), float(x2 - x1), float(y2 - y1))
        p.drawRect(rect)
        label = f"{names.get(b['cls'], str(b['cls']))} {b['conf']:.2f}"
        tx = int(x1) + 2
        ty = int(y1) + 14
        metrics_rect = QRect(tx - 2, ty - 12, max(40, len(label) * 7), 14)
        p.fillRect(metrics_rect, QColor(0, 0, 0, 120))
        p.drawText(tx, ty, label)
    p.end()
    return pix


def overlay_top3_left(pix: QPixmap, top_items):
    # Draw semi-transparent box at top-left with up to 3 lines
    from PyQt6.QtGui import QColor
    p = QPainter(pix)
    p.setPen(QPen(Qt.GlobalColor.white))
    font = QFont(); font.setPointSize(10); p.setFont(font)
    lines = [f"{nm}: {sc:.2f}" for nm, sc in top_items[:3]]
    max_w = max(len(s) for s in lines) * 7 + 10 if lines else 60
    line_h = 16
    bg_h = line_h * len(lines) + 6
    bg = QRect(6, 6, max_w, bg_h)
    p.fillRect(bg, QColor(0, 0, 0, 140))
    y = 6 + line_h
    for s in lines:
        p.drawText(12, y, s)
        y += line_h
    p.end()
    return pix
