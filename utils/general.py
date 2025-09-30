import cv2
import socket
import numpy as np
from PIL import Image


def load_rgb(image_path):
    img_bgr = cv2.imread(image_path)    
    img = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)
    img_pil = Image.fromarray(img)
    w, h = img_pil.size
    return img, img_pil, w, h

def load_depth(depth_path):    
    return np.load(depth_path)

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Doesn't need to be reachable
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP