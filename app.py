"""Backward-compatible entry point."""

from src.ergo_sensor.app import app, socketio

if __name__ == "__main__":
    socketio.run(app, host="0.0.0.0", port=5000)
