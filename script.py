import os
import io
from pathlib import Path
import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow import keras

import gradio as gr


MODEL_PATH = Path(__file__).with_name("mnist_cnn.h5")


def build_model(input_shape=(28, 28, 1)):
	model = keras.models.Sequential([
		keras.layers.Input(shape=input_shape),
		keras.layers.Conv2D(32, 3, activation="relu"),
		keras.layers.MaxPool2D(),
		keras.layers.Conv2D(64, 3, activation="relu"),
		keras.layers.MaxPool2D(),
		keras.layers.Flatten(),
		keras.layers.Dense(128, activation="relu"),
		keras.layers.Dense(10, activation="softmax"),
	])
	model.compile(optimizer="adam",
				  loss="sparse_categorical_crossentropy",
				  metrics=["accuracy"])
	return model


def ensure_model(path=MODEL_PATH, epochs=3):
	"""Load model if exists otherwise train on MNIST and save it."""
	if path.exists():
		print(f"Loading model from {path}")
		return keras.models.load_model(path)

	print("No saved model found - training a small model on MNIST. This may take a few minutes...")
	(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
	x_train = x_train.astype("float32") / 255.0
	x_test = x_test.astype("float32") / 255.0

	x_train = np.expand_dims(x_train, -1)
	x_test = np.expand_dims(x_test, -1)

	model = build_model(input_shape=(28, 28, 1))
	model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=epochs, batch_size=128)
	model.save(path)
	print(f"Model trained and saved to {path}")
	return model


def preprocess(image) -> np.ndarray:
	"""Convert input image (PIL or ndarray) to 28x28 grayscale normalized array for MNIST model."""
	# Log incoming type for debugging
	try:
		_preview = str(type(image))
	except Exception:
		_preview = "<unrepresentable>"
	print(f"preprocess: incoming type={_preview}")

	# Flatten nested dicts and try common keys
	def _extract_from_dict(d):
		# prefer explicit keys
		for key in ("image", "img", "data", "image_data", "mask", "imageUrl", "image_url", "imageBase64", "image_data_url"):
			if key in d:
				return d[key]
		# try values that look useful
		for v in d.values():
			if isinstance(v, (str, bytes)) or hasattr(v, "ndim") or isinstance(v, (list, tuple)):
				return v
		# nothing useful
		return None

	# attempt to flatten multiple levels
	max_unwrap = 3
	unwrap_count = 0
	while isinstance(image, dict) and unwrap_count < max_unwrap:
		res = _extract_from_dict(image)
		if res is None:
			# nothing useful found at this level
			break
		# replace image with extracted candidate and continue unwrapping
		image = res
		unwrap_count += 1
	# If we still have a dict, print a short, JSON-safe summary to aid debugging
	if isinstance(image, dict):
		try:
			# summarize keys and simple value types/sizes
			summary = {}
			for k, v in list(image.items())[:20]:
				vt = type(v).__name__
				if isinstance(v, (list, tuple)):
					summary[k] = f"list(len={len(v)})"
				elif hasattr(v, "shape"):
					summary[k] = f"ndarray(shape={getattr(v, 'shape')})"
				elif isinstance(v, (str, bytes)) and len(v) > 200:
					summary[k] = f"{vt}(len={len(v)})"
				else:
					summary[k] = vt
			print(f"preprocess: remaining dict summary={summary}")
		except Exception:
			print("preprocess: remaining dict (unable to summarize)")

	# If image is a data URL (base64), decode it
	if isinstance(image, str) and image.startswith("data:"):
		import base64
		from io import BytesIO
		header, b64 = image.split(',', 1)
		data = base64.b64decode(b64)
		image = Image.open(BytesIO(data)).convert("RGBA")

	# If image is a plain base64 string (without data: prefix)
	if isinstance(image, str) and all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=\n\r" for c in image.strip()):
		try:
			import base64
			from io import BytesIO
			data = base64.b64decode(image)
			image = Image.open(BytesIO(data)).convert("RGBA")
		except Exception:
			# not a decodable base64 image
			pass
	if isinstance(image, np.ndarray):
		# gradio sketchpad can return RGBA arrays
		if image.ndim == 3:
			mode = None
			if image.shape[2] == 4:
				mode = "RGBA"
			elif image.shape[2] == 3:
				mode = "RGB"
			image = Image.fromarray(image.astype('uint8'), mode=mode)
		else:
			image = Image.fromarray(image.astype('uint8'))

	# If it's a bytes object, try to open as image
	if isinstance(image, (bytes, bytearray)):
		image = Image.open(io.BytesIO(image))

	# At this point, ensure we have a PIL Image-like object
	if not hasattr(image, "convert"):
		# Before raising, try one more common case: sometimes Gradio returns a dict like
		# { 'image': { 'data': [...], 'width':..., 'height':... } } where inner 'data' is a flat list
		if isinstance(image, dict):
			# try to find a flat pixel buffer under common nested keys
			for candidate_key in ("image", "img", "data", "pixels", "pixel", "image_data"):
				inner = image.get(candidate_key)
				if isinstance(inner, dict):
					# look for 'data' array + width/height
					data = inner.get("data") or inner.get("pixels") or inner.get("pixel")
					w = inner.get("width") or inner.get("w")
					h = inner.get("height") or inner.get("h")
					if isinstance(data, (list, tuple)) and w and h:
						try:
							arr = np.array(data, dtype=np.uint8)
							arr = arr.reshape((int(h), int(w), -1))
							image = Image.fromarray(arr)
							break
						except Exception:
							# failed to reshape/convert - try other fallbacks
							pass
				# if candidate is a flat list directly
				if isinstance(inner, (list, tuple)) and len(inner) > 0:
					# guess it's a flat grayscale buffer – try to infer square root
					n = len(inner)
					root = int(np.sqrt(n))
					if root * root == n:
						arr = np.array(inner, dtype=np.uint8).reshape((root, root))
						image = Image.fromarray(arr)
		# still not an image-like object — raise a clearer error
		if not hasattr(image, "convert"):
			raise TypeError(f"preprocess: unsupported image type {type(image)}; expected PIL.Image, ndarray, bytes, or data-url. See console for dict summary.")

	img = image.convert("L")  # grayscale
	arr = np.array(img)
	# If background is dark and drawing is light, invert so digits are dark on light background
	if arr.mean() < 128:
		arr = 255 - arr

	img = Image.fromarray(arr)
	# Pillow changed the resampling constants in recent versions
	try:
		resample_filter = Image.Resampling.LANCZOS  # Pillow >=9
	except Exception:
		try:
			resample_filter = Image.LANCZOS
		except Exception:
			resample_filter = Image.BILINEAR
	img = img.resize((28, 28), resample=resample_filter)
	arr = np.array(img).astype("float32") / 255.0
	arr = arr.reshape(1, 28, 28, 1)
	return arr, img


def predict(image, model):
	x, processed_img = preprocess(image)
	preds = model.predict(x)[0]
	top_label = int(np.argmax(preds))
	# build mapping for gr.Label
	probs = {str(i): float(preds[i]) for i in range(10)}
	return probs, processed_img


def main(share: bool = False):
	model = ensure_model()

	with gr.Blocks() as demo:
		gr.Markdown("# 手書き数字認識 (MNIST)\n下のスケッチパッドに数字を描いて「Predict」を押してください。")
		with gr.Row():
			sketch = gr.Sketchpad(label="描画してください (0-9)", scale=10)
			with gr.Column():
				btn = gr.Button("Predict")
				label = gr.Label(label="予測 (上位3)")
				proc = gr.Image(label="前処理済み (28x28)")
				errors = gr.Textbox(label="エラーメッセージ", interactive=False)

		def on_predict(img):
			import traceback
			try:
				probs, pimg = predict(img, model)
				# gr.Label will show the top labels automatically from the dict; but we limit display to top 3
				# So build ordered dict of top 3
				top_idx = sorted(probs.keys(), key=lambda k: probs[k], reverse=True)[:3]
				top_dict = {k: probs[k] for k in top_idx}
				return top_dict, pimg, ""
			except Exception as e:
				# print traceback to console for debugging
				traceback.print_exc()
				return {}, None, f"Error: {e}\nSee terminal for traceback."

		btn.click(on_predict, inputs=[sketch], outputs=[label, proc, errors])

	demo.launch(share=share)


if __name__ == "__main__":
	import argparse

	parser = argparse.ArgumentParser(description="Run MNIST Gradio app")
	parser.add_argument("--share", action="store_true", help="Create a public Gradio shareable link")
	args = parser.parse_args()
	main(share=args.share)
