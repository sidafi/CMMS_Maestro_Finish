from tflite_runtime.interpreter import load_delegate
import time

print("=" * 60)
print("TES CORAL EDGE TPU")
print("=" * 60)

print("\nMemuat Edge TPU...")

try:
    delegate = load_delegate(
        r"C:\Windows\System32\edgetpu.dll",
        {"device": "usb"}
    )

    print("\n*** DELEGATE OK ***")
    print("Coral berhasil diakses.")

except Exception as e:
    print("\n*** DELEGATE GAGAL ***")
    print("Error:", repr(e))

print("\nSelesai.")
time.sleep(2)