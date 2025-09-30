import tornado
from utils.general import get_local_ip
from utils.servers.teleop_button.server import make_app


local_ip = get_local_ip()
port = 8888

app = make_app()
app.listen(port)
print(f"Listening at http://{local_ip}:{port}")
tornado.ioloop.IOLoop.current().start()
