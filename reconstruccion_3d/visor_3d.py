"""
visor_3d.py
===========
Visor interactivo 3D del esqueleto reconstruido (HMR2 / 4D-Humans).
Carga los PKL (frame_*_0.pkl) y las imagenes de una carpeta y muestra el
esqueleto 3D navegable, con opcion de exportar a video MP4.

Incluye limpieza de anomalias de tracking (ID switches): si el desplazamiento
de la pelvis entre frames supera un umbral (40 cm), se mantiene la pose
anterior.

Controles:
  - Raton: rotar
  - Rueda: zoom
  - Flechas izq/der: frame anterior/siguiente
  - Espacio: play/pausa
  - R: resetear camara
  - T: mostrar/ocultar textura de imagen
  - Ctrl+O: abrir carpeta | Ctrl+E: exportar video

Requiere: PyQt5, PyOpenGL, opencv-python, numpy.

Uso:
  python visor_3d.py
"""

import sys
import os
import numpy as np
import cv2
import pickle
import glob
from PyQt5.QtWidgets import (QApplication, QMainWindow, QOpenGLWidget, QAction,
                             QFileDialog, QMessageBox, QFrame, QVBoxLayout, QProgressDialog)
from PyQt5.QtCore import Qt, QTimer, QPoint
from PyQt5.QtGui import QMouseEvent, QWheelEvent, QKeyEvent, QImage
from OpenGL.GL import *
from OpenGL.GLU import *

# Conexiones del esqueleto OP25 (4D-Humans / OpenPose)
SKELETON_CONNECTIONS = [
    (0, 1), (0, 15), (0, 16), (15, 17), (16, 18),  # cabeza y cara
    (1, 2), (2, 3), (3, 4),                        # brazo derecho
    (1, 5), (5, 6), (6, 7),                        # brazo izquierdo
    (1, 8),                                        # cuello a pelvis
    (8, 9), (9, 10), (10, 11),                     # pierna derecha
    (11, 22), (11, 24), (22, 23),                  # pie derecho
    (8, 12), (12, 13), (13, 14),                   # pierna izquierda
    (14, 19), (14, 21), (19, 20)                   # pie izquierdo
]


class SkeletonViewer(QOpenGLWidget):
    def __init__(self, folder_path, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.folder_path = folder_path
        self.current_frame = 0

        self.rotation_x = -15.0
        self.rotation_y = -45.0
        self.distance = 5.0
        self.zoom_speed = 0.5
        self.last_pos = QPoint()

        self.image_texture = None
        self.show_texture = True

        self.pkl_files = sorted(glob.glob(os.path.join(folder_path, "*_0.pkl")))
        self.image_paths = sorted(glob.glob(os.path.join(folder_path, "*_0.jpg")) +
                                  glob.glob(os.path.join(folder_path, "*_0.png")))

        if not self.pkl_files:
            QMessageBox.critical(self, 'Error', f'No se encontraron PKLs (*_0.pkl) en:\n{folder_path}')
            return

        self.cleaned_joints = []
        self.preprocess_tracking_data()
        self.total_frames = min(len(self.cleaned_joints), max(len(self.image_paths), 1))

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.advance_frame)

    def advance_frame(self):
        if self.current_frame < (self.total_frames - 1):
            self.current_frame += 1
            self.load_image_texture()
            self.update()
        else:
            self.timer.stop()

    def preprocess_tracking_data(self):
        """Corrige ID switches: descarta saltos mayores de 40 cm."""
        print("Limpiando anomalias de tracking...")
        last_valid = None
        jump_threshold = 0.40

        for pkl_path in self.pkl_files:
            try:
                with open(pkl_path, 'rb') as f:
                    data = pickle.load(f)
                if not isinstance(data, dict) or 'pred_keypoints_3d' not in data:
                    self.cleaned_joints.append(last_valid); continue
                joints = data['pred_keypoints_3d']
                if hasattr(joints, 'shape') and len(joints.shape) == 3:
                    joints = joints[0]
                joints = np.array(joints)
                joints[:, 1] *= -1  # invertir Y para OpenGL
                if last_valid is not None:
                    dist = np.linalg.norm(joints[8] - last_valid[8])
                    if dist > jump_threshold:
                        joints = last_valid.copy()
                last_valid = joints
                self.cleaned_joints.append(joints)
            except Exception:
                self.cleaned_joints.append(last_valid)
        print("Datos cargados.")

    def export_video(self, output_path):
        if self.timer.isActive():
            self.timer.stop()
        print(f"Exportando video a: {output_path}")
        width, height = self.width(), self.height()
        out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (width, height))
        original = self.current_frame
        progress = QProgressDialog("Exportando video...", "Cancelar", 0, self.total_frames, self)
        progress.setWindowModality(Qt.WindowModal)
        for i in range(self.total_frames):
            if progress.wasCanceled(): break
            self.current_frame = i
            self.load_image_texture()
            self.repaint()
            image = self.grabFramebuffer().convertToFormat(QImage.Format_RGB888)
            ptr = image.bits(); ptr.setsize(image.byteCount())
            arr = np.array(ptr).reshape(height, width, 3)
            out.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            progress.setValue(i)
        out.release()
        progress.setValue(self.total_frames)
        self.current_frame = original
        self.load_image_texture(); self.update()
        print("Exportacion finalizada.")

    def draw_grid_plane(self):
        glLineWidth(1.0); glColor3f(0.5, 0.5, 0.5)
        glBegin(GL_LINES)
        for i in range(-10, 11):
            glVertex3f(i, 0.0, -10); glVertex3f(i, 0.0, 10)
            glVertex3f(-10, 0.0, i); glVertex3f(10, 0.0, i)
        glEnd()

    def initializeGL(self):
        glClearColor(0.15, 0.15, 0.15, 1.0)
        glEnable(GL_DEPTH_TEST); glEnable(GL_LIGHT0); glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE); glShadeModel(GL_SMOOTH)
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.3, 0.3, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.8, 0.8, 0.8, 1.0])
        glLightfv(GL_LIGHT0, GL_POSITION, [1.0, 1.0, 1.0, 0.0])
        self.quadratic = gluNewQuadric()
        gluQuadricNormals(self.quadratic, GLU_SMOOTH)
        self.load_image_texture()

    def resizeGL(self, width, height):
        if height == 0: height = 1
        glViewport(0, 0, width, height)
        glMatrixMode(GL_PROJECTION); glLoadIdentity()
        gluPerspective(45, width / height, 0.1, 100.0)
        glMatrixMode(GL_MODELVIEW)

    def load_image_texture(self):
        if not self.image_paths or self.current_frame >= len(self.image_paths): return
        img_path = self.image_paths[self.current_frame]
        if os.path.exists(img_path):
            image = cv2.imread(img_path)
            if image is None: return
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.flip(image, 0)
            h, w, _ = image.shape
            if self.image_texture is not None:
                glDeleteTextures([self.image_texture])
            self.image_texture = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self.image_texture)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, image.tobytes())
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)

    def draw_image_plane(self):
        glMatrixMode(GL_PROJECTION); glPushMatrix(); glLoadIdentity()
        glOrtho(0, self.width(), 0, self.height(), -1, 1)
        glMatrixMode(GL_MODELVIEW); glPushMatrix(); glLoadIdentity()
        qw, qh, margin = self.width()/4, self.height()/4, 20
        glTranslatef(self.width()-qw-margin, margin, 0)
        glDisable(GL_DEPTH_TEST); glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self.image_texture); glColor3f(1, 1, 1)
        glBegin(GL_QUADS)
        glTexCoord2f(0, 0); glVertex3f(0, 0, 0)
        glTexCoord2f(1, 0); glVertex3f(qw, 0, 0)
        glTexCoord2f(1, 1); glVertex3f(qw, qh, 0)
        glTexCoord2f(0, 1); glVertex3f(0, qh, 0)
        glEnd()
        glDisable(GL_TEXTURE_2D); glEnable(GL_DEPTH_TEST)
        glPopMatrix(); glMatrixMode(GL_PROJECTION); glPopMatrix(); glMatrixMode(GL_MODELVIEW)

    def paintGL(self):
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); glLoadIdentity()
        glTranslatef(0.0, -1.0, -self.distance)
        glRotatef(self.rotation_x, 1.0, 0.0, 0.0)
        glRotatef(self.rotation_y, 0.0, 1.0, 0.0)
        self.draw_grid_plane(); self.draw_axes(); self.draw_skeleton_3d()
        if self.show_texture and self.image_texture is not None:
            self.draw_image_plane()

    def draw_axes(self):
        glPushMatrix(); glTranslatef(-2.0, 0.0, -2.0); glLineWidth(2.0)
        glBegin(GL_LINES)
        glColor3f(1, 0, 0); glVertex3f(0, 0, 0); glVertex3f(0.5, 0, 0)
        glColor3f(0, 1, 0); glVertex3f(0, 0, 0); glVertex3f(0, 0.5, 0)
        glColor3f(0, 0, 1); glVertex3f(0, 0, 0); glVertex3f(0, 0, 0.5)
        glEnd(); glPopMatrix()

    def draw_skeleton_3d(self):
        if self.current_frame >= len(self.cleaned_joints): return
        base = self.cleaned_joints[self.current_frame]
        if base is None: return
        joints = base.copy()
        joints[:, 1] -= np.min(joints[:, 1])
        glPushMatrix()
        glColor3f(1.0, 1.0, 0.0)
        n = joints.shape[0]
        for i in range(min(n, 25)):
            glPushMatrix(); glTranslatef(*joints[i])
            gluSphere(self.quadratic, 0.02, 16, 16); glPopMatrix()
        glLineWidth(4.0); glColor3f(0.2, 0.6, 1.0)
        glBegin(GL_LINES)
        for a, b in SKELETON_CONNECTIONS:
            if a < n and b < n:
                glVertex3f(*joints[a]); glVertex3f(*joints[b])
        glEnd()
        glPopMatrix()

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        if key == Qt.Key_R:
            self.rotation_x, self.rotation_y, self.distance = -15.0, -45.0, 5.0
        elif key == Qt.Key_T:
            self.show_texture = not self.show_texture
        elif key == Qt.Key_Right and self.current_frame < self.total_frames-1:
            self.current_frame += 1; self.load_image_texture()
        elif key == Qt.Key_Left and self.current_frame > 0:
            self.current_frame -= 1; self.load_image_texture()
        elif key == Qt.Key_Space:
            self.timer.stop() if self.timer.isActive() else self.timer.start(33)
        self.update()

    def wheelEvent(self, event: QWheelEvent):
        self.distance += -self.zoom_speed if event.angleDelta().y() > 0 else self.zoom_speed
        self.distance = max(0.5, min(self.distance, 50.0))
        self.update()

    def mousePressEvent(self, event: QMouseEvent):
        self.last_pos = event.pos()

    def mouseMoveEvent(self, event: QMouseEvent):
        dx = event.x() - self.last_pos.x()
        dy = event.y() - self.last_pos.y()
        self.rotation_x += dy * 0.5
        self.rotation_y += dx * 0.5
        self.last_pos = event.pos()
        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Visor Biomecanico 3D (4D-Humans / OpenPose)")
        self.setGeometry(100, 100, 1280, 800)
        self.viewer = None
        self._createActions()
        self._createMenuBar()
        frame = QFrame(); frame.setLayout(QVBoxLayout())
        self.setCentralWidget(frame)

    def _createMenuBar(self):
        fileMenu = self.menuBar().addMenu("&Archivo")
        fileMenu.addAction(self.openAction)
        fileMenu.addAction(self.exportAction)
        fileMenu.addSeparator()
        fileMenu.addAction(self.exitAction)

    def _createActions(self):
        self.openAction = QAction("&Abrir carpeta de resultados...", self)
        self.openAction.setShortcut("Ctrl+O")
        self.openAction.triggered.connect(self.openFolder)
        self.exportAction = QAction("&Exportar como video...", self)
        self.exportAction.setShortcut("Ctrl+E")
        self.exportAction.triggered.connect(self.exportVideo)
        self.exportAction.setEnabled(False)
        self.exitAction = QAction("&Salir", self)
        self.exitAction.triggered.connect(self.close)

    def openFolder(self):
        folder = str(QFileDialog.getExistingDirectory(self, "Selecciona carpeta con PKLs e imagenes"))
        if folder and os.path.isdir(folder):
            self.viewer = SkeletonViewer(folder, self)
            self.setCentralWidget(self.viewer)
            self.viewer.setFocus()
            self.exportAction.setEnabled(True)

    def exportVideo(self):
        if not self.viewer: return
        output_path, _ = QFileDialog.getSaveFileName(self, "Guardar video", "output_walk.mp4", "MP4 (*.mp4)")
        if output_path:
            self.viewer.export_video(output_path)
            QMessageBox.information(self, "Exito", f"Video exportado:\n{output_path}")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
