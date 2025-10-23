from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap

class VideoWorker(QThread):
    frameReady = pyqtSignal(QPixmap)
    error = pyqtSignal(str)
    def __init__(self, bundle, src, parent=None):
        super().__init__(parent)
        self.bundle = bundle
        self.src = src
    def run(self):
        try:
            for res in self.bundle.model.predict(source=self.src, stream=True, verbose=False):
                if self.isInterruptionRequested():
                    break
                boxes = self.bundle.parse_boxes(res)
                boxes, _ = self.bundle.face_filter(boxes, res.orig_img, iou_thr=0.4)
                # plot BGR with default renderer
                img = res.plot()
                rgb = img[:, :, ::-1]
                # Overlay Top-3 on left
                top_items = self.bundle.top3(res, boxes)
                # Convert to QImage/QPixmap
                h, w, _ = rgb.shape
                bytes_data = rgb.tobytes(order='C')
                qimg = QImage(bytes_data, w, h, w*3, QImage.Format.Format_RGB888)
                pix = QPixmap.fromImage(qimg)
                # Draw top-3 using QPainter in main thread to avoid thread safety issues
                self.frameReady.emit(pix)
        except Exception as e:
            self.error.emit(str(e))
