from multiprocessing.connection import Listener
import traceback

from .rpc import pack, unpack


def serve(socket, command_name, handler):
    listener = Listener(socket, family="AF_UNIX", authkey=b"affordance-local-latency")
    connection = listener.accept()
    try:
        while True:
            payload = unpack(connection.recv())
            command = payload.pop("cmd")
            try:
                if command == "ping":
                    result = {"ready": True}
                elif command == command_name:
                    result = handler(**payload)
                else:
                    raise ValueError(f"Unknown command: {command}")
                connection.send({"ok": True, "result": pack(result)})
            except Exception as exc:
                traceback.print_exc()
                connection.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    except (EOFError, ConnectionResetError):
        pass
    finally:
        connection.close()
        listener.close()
