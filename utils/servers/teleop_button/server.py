import json
import threading
import websocket
import tornado.web
import tornado.websocket

listeners = set()


class IndexHandler(tornado.web.RequestHandler):
    def get(self):
        self.render("index.html")

class GripperWebSocket(tornado.websocket.WebSocketHandler):
    def open(self):
        print("Gripper WebSocket opened")

    def on_message(self, message):
        try:
            data = json.loads(message)
            self.broadcast_to_listeners(data)

        except Exception as e:
            print(f"Invalid message: {message}, error: {e}")

    def on_close(self):
        print("Gripper WebSocket closed")

    def broadcast_to_listeners(self, data):
        message = json.dumps(data)
        for client in list(listeners):
            try:
                client.write_message(message)
            except:
                listeners.discard(client)  # Remove dead clients

class ListenerWebSocket(tornado.websocket.WebSocketHandler):
    def open(self):
        print("Listener connected")
        listeners.add(self)

    def on_message(self, message):
        print("Listener received message (ignored)")

    def on_close(self):
        print("Listener disconnected")
        listeners.discard(self)

class GripperListener:
    def __init__(self, local_ip, port):
        url = f"ws://{local_ip}:{port}/ws/listen"
        self.record_status = None
        self.slider_value = None
        self.data = {}

        self.ws = websocket.WebSocketApp(
            url,
            on_message=self._on_message,
            on_close=self._on_close,
            on_open=self._on_open
        )

        self.running = True
        self.thread = threading.Thread(target=self.ws.run_forever, daemon=True)
        self.thread.start()

    def _on_open(self, ws):
        print("Connected to WebSocket")

    def _on_message(self, ws, message):
        try:
            data = json.loads(message)
            for key, value in data.items():
                self.data[key] = value
        except json.JSONDecodeError as e:
            print("Invalid JSON:", e)

    def _on_close(self, ws, close_status_code, close_msg):
        print("WebSocket closed")

    def get_data(self):
        return self.data

    def stop(self):
        self.running = False
        self.ws.close()
        self.thread.join()

def make_app():
    return tornado.web.Application([
        (r"/", IndexHandler),
        (r"/ws/gripper", GripperWebSocket),
        (r"/ws/listen", ListenerWebSocket),
    ],
    debug=True)

