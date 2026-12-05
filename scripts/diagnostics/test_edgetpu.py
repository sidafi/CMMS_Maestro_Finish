from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import tflite_runtime.interpreter as tflite

MODEL = str(ROOT / "models/sensor/model_mandor_quant_edgetpu.tflite")

print("Memuat model Edge TPU...")

try:
    interpreter = tflite.Interpreter(
        model_path=MODEL,
        experimental_delegates=[
            tflite.load_delegate(
                r"C:\Windows\System32\edgetpu.dll",
                {"device": "usb"}
            )
        ]
    )

    interpreter.allocate_tensors()

    print("===================================")
    print("CORAL EDGE TPU BERHASIL TERDETEKSI")
    print("===================================")

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("Input :", input_details)
    print("Output:", output_details)

except Exception as e:
    print("[EDGE TPU TEST FAILED]", repr(e))
    print("Fallback: hardware Coral USB belum terdeteksi atau DLL delegate gagal dimuat.")