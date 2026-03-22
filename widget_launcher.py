import webview
import os
import sys

# Path to the widget HTML
html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'widget.html')
url = f'file:///{html_path.replace(os.sep, "/")}'

# Screen positioning — bottom-right corner
import ctypes
user32 = ctypes.windll.user32
screen_w = user32.GetSystemMetrics(0)
screen_h = user32.GetSystemMetrics(1)

widget_w = 380
widget_h_collapsed = 62   # matches CSS collapsed height + padding
taskbar_offset = 60       # approximate taskbar height

x = screen_w - widget_w - 24
y = screen_h - taskbar_offset - widget_h_collapsed - 24

window = webview.create_window(
    title='Stack AI',
    url=url,
    width=widget_w,
    height=widget_h_collapsed,
    x=x,
    y=y,
    resizable=True,
    frameless=True,
    on_top=True,
    background_color='#ffffff',
    transparent=False,
    min_size=(widget_w, widget_h_collapsed),
    shadow=True,
)

def on_loaded():
    # Expose a Python function to let the HTML resize the native window
    window.expose(resize_window)

def resize_window(height):
    window.resize(widget_w, int(height))

webview.start(on_loaded, debug=False)
