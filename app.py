from dashboard.interface import build_interface

if __name__ == "__main__":
    build_interface().launch(server_name="127.0.0.1", server_port=7860, share=False)
