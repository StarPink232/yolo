import sys
from PyQt6.QtWidgets import QApplication
from app.ui import YOLOApp

def main():
    app = QApplication(sys.argv)
    w = YOLOApp()
    w.show()
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
