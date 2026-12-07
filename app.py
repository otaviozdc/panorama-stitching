"""Interface web local para enviar imagens e gerar um panorama.

Execute `python3 app.py` e abra http://127.0.0.1:8000 no navegador. A interface usa
somente a biblioteca padrão para HTTP; o processamento usa o pipeline do projeto.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import unicodedata

import cv2
import numpy as np

from src.registration import register
from src.rendering import render

MAX_UPLOAD_BYTES = 200 * 1024 * 1024
RESULTS_DIR = Path(__file__).resolve().parent / "img" / "results"

PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Panorama Stitching</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif;
      color: #172033; background: #f3f6fb; }
    * { box-sizing: border-box; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 28px 16px; }
    main { width: min(760px, 100%); background: #fff; border: 1px solid #e1e7f0;
      border-radius: 20px; box-shadow: 0 18px 55px #24304a12; padding: clamp(22px, 5vw, 42px); }
    h1 { margin: 0 0 8px; font-size: clamp(1.6rem, 4vw, 2.2rem); letter-spacing: -.035em; }
    .intro { color: #596579; margin: 0 0 28px; line-height: 1.55; }
    .drop { display: grid; place-items: center; min-height: 150px; padding: 20px;
      border: 2px dashed #aab7ca; border-radius: 14px; background: #f8faff; text-align: center; }
    .drop strong { display: block; margin-bottom: 6px; }
    .drop p { color: #68758a; margin: 0 0 14px; font-size: .92rem; }
    input[type=file] { max-width: 100%; }
    .files { margin: 10px 0 0; color: #596579; font-size: .9rem; min-height: 1.3em; }
    .options { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px;
      margin: 22px 0; }
    label.option { display: grid; gap: 7px; color: #455168; font-size: .9rem; font-weight: 600; }
    select { width: 100%; border: 1px solid #ccd5e2; border-radius: 9px; padding: 11px 12px;
      color: #172033; background: white; font: inherit; }
    .check { display: flex; gap: 9px; align-items: center; margin: 0 0 20px; color: #455168; }
    button { border: 0; border-radius: 10px; background: #315fce; color: white; padding: 13px 19px;
      font: inherit; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .55; cursor: wait; }
    .status { min-height: 24px; margin: 14px 0; color: #455168; }
    .result { margin-top: 28px; }
    .result h2 { margin: 0 0 8px; font-size: 1.2rem; }
    .result img { display: block; width: 100%; max-height: 65vh; object-fit: contain;
      background: #edf1f7; border-radius: 12px; }
    .download { display: inline-block; margin-top: 12px; color: #315fce; font-weight: 700; }
    @media (max-width: 560px) { .options { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <h1>Monte seu panorama</h1>
  <p class="intro">Envie fotos com áreas sobrepostas. O sistema encontra os pontos em comum,
    alinha as imagens e combina o resultado.</p>
  <form id="form">
    <div class="drop">
      <div>
        <strong>Escolha duas ou mais imagens</strong>
        <p>JPG, PNG, TIFF ou outros formatos aceitos pelo OpenCV</p>
        <input id="images" name="images" type="file" accept="image/*" multiple required>
        <div id="files" class="files">Nenhuma imagem selecionada</div>
      </div>
    </div>
    <div class="options">
      <label class="option">Efeito de composição
        <select name="blend">
          <option value="multiband" selected>Multi-band (recomendado)</option>
          <option value="linear">Linear</option>
          <option value="none">Sem blending</option>
        </select>
      </label>
      <label class="option">Níveis do multi-band
        <select name="bands">
          <option value="3">3 níveis</option>
          <option value="5" selected>5 níveis</option>
          <option value="7">7 níveis</option>
        </select>
      </label>
    </div>
    <label class="check"><input type="checkbox" name="gain" checked> Corrigir diferenças de exposição</label>
    <button id="submit" type="submit">Gerar panorama</button>
  </form>
  <p id="status" class="status" role="status" aria-live="polite"></p>
  <section id="result" class="result" hidden>
    <h2>Panorama pronto</h2>
    <p id="details" class="intro"></p>
    <img id="preview" alt="Panorama gerado">
    <a id="download" class="download" href="/download" download="panorama.png">Baixar panorama PNG</a>
  </section>
</main>
<script>
  const form = document.querySelector('#form');
  const input = document.querySelector('#images');
  const button = document.querySelector('#submit');
  const status = document.querySelector('#status');
  input.addEventListener('change', () => {
    const files = [...input.files];
    document.querySelector('#files').textContent = files.length
      ? files.map(f => f.name).join(', ') : 'Nenhuma imagem selecionada';
    status.textContent = files.length ? 'Seleção atualizada. Clique em Gerar panorama.' : '';
    document.querySelector('#result').hidden = true;
  });
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (input.files.length < 2) {
      status.textContent = 'Selecione pelo menos duas imagens.';
      return;
    }
    button.disabled = true;
    status.textContent = 'Alinhando e combinando as imagens… Isso pode levar alguns instantes.';
    document.querySelector('#result').hidden = true;
    try {
      const response = await fetch('/stitch', { method: 'POST', body: new FormData(form) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Não foi possível gerar o panorama.');
      document.querySelector('#preview').src = `/result.png?v=${Date.now()}`;
      document.querySelector('#details').textContent = data.message;
      const download = document.querySelector('#download');
      download.href = `/download?v=${Date.now()}`;
      download.download = data.filename;
      document.querySelector('#result').hidden = false;
      status.textContent = 'Concluído.';
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  });
</script>
</body>
</html>"""


def _decode_image(filename: str, data: bytes) -> np.ndarray:
    """Decodifica bytes enviados pelo navegador para RGB float32 [0,1]."""
    raw = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("Não foi possível abrir uma das imagens enviadas.")
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.ndim == 3 and raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    elif raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError("Uma das imagens usa um formato não suportado.")
    if np.issubdtype(raw.dtype, np.integer):
        image = raw.astype(np.float32) / np.float32(np.iinfo(raw.dtype).max)
    else:
        image = raw.astype(np.float32)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.clip(rgb, 0.0, 1.0)


def _result_filename(uploads: list[tuple[str, bytes]], blend: str,
                     bands: int, gain: bool) -> str:
    """Nome descritivo no padrão de img/results, incluindo a configuração aplicada."""
    stems = [Path(filename).stem for filename, _ in uploads]
    common = os.path.commonprefix(stems).rstrip("._- ")
    common = re.sub(r"\d+$", "", common).rstrip("._- ")
    source = unicodedata.normalize("NFKD", common).encode("ascii", "ignore").decode()
    source = re.sub(r"[^a-zA-Z0-9]+", "-", source).strip("-").lower() or "imagens"

    blend_label = {
        "none": "without-blending",
        "linear": "linear",
        "multiband": f"multi-band-{bands}-levels",
    }[blend]
    exposure_label = "with-exposure-correction" if gain else "without-exposure-correction"
    return f"panorama-{source}-{blend_label}-{exposure_label}.png"


def _next_result_path(filename: str) -> Path:
    """Evita sobrescrever um resultado anterior com a mesma configuração."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    index = 2
    while path.exists():
        path = RESULTS_DIR / f"{Path(filename).stem}-{index}.png"
        index += 1
    return path


class PanoramaHandler(BaseHTTPRequestHandler):
    server: "PanoramaServer"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict[str, object]) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path.startswith("/result.png"):
            with self.server.result_lock:
                result = self.server.latest_png
            if result is None:
                self._json(404, {"error": "Gere um panorama primeiro."})
            else:
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(result)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(result)
        elif self.path.startswith("/download"):
            with self.server.result_lock:
                result = self.server.latest_png
                filename = self.server.latest_filename
            if result is None or filename is None:
                self._json(404, {"error": "Gere um panorama primeiro."})
            else:
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(result)))
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(result)
        else:
            self._json(404, {"error": "Página não encontrada."})

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        if self.path != "/stitch":
            self._json(404, {"error": "Rota não encontrada."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "Tamanho da requisição inválido."})
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self._json(413, {"error": "Envie arquivos totalizando no máximo 200 MB."})
            return
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("multipart/form-data"):
            self._json(400, {"error": "Envie as imagens pelo formulário da página."})
            return
        body = self.rfile.read(length)
        try:
            message = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("ascii") + body)
            uploads: list[tuple[str, bytes]] = []
            fields: dict[str, str] = {}
            if not message.is_multipart():
                raise ValueError("formulário multipart inválido")
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                filename = part.get_filename()
                data = part.get_payload(decode=True) or b""
                if name == "images" and filename and data:
                    uploads.append((filename, data))
                elif name and not filename:
                    fields[name] = part.get_content().strip()
            if len(uploads) < 2:
                raise ValueError("Selecione pelo menos duas imagens válidas.")
            if sum(len(data) for _, data in uploads) > MAX_UPLOAD_BYTES:
                raise ValueError("Envie arquivos totalizando no máximo 200 MB.")
            blend = fields.get("blend", "multiband")
            if blend not in {"none", "linear", "multiband"}:
                raise ValueError("Modo de blending inválido.")
            bands = int(fields.get("bands", "5"))
            if bands not in {3, 5, 7}:
                raise ValueError("Escolha 3, 5 ou 7 níveis.")

            images = [_decode_image(filename, data) for filename, data in uploads]
            # sequências de benchmark têm sobreposição real, mas podem ter variações de
            # exposição/textura que deixam o filtro padrão (beta=0.3) rígido demais
            # beta=0.1 ainda exige consenso RANSAC e funciona melhor nesses pares
            registration = register(images, seed=0, beta=0.1)
            registered = sum(H is not None for H in registration.homographies)
            if registered < 2:
                raise ValueError(
                    "Não foi possível encontrar sobreposição suficiente entre as imagens. "
                    "Tente uma sequência contínua com áreas em comum."
                )
            try:
                panorama = render(registration, blend=blend,
                                  gain=(fields.get("gain") == "on"),
                                  n_bands=bands, crop=True)
            except ValueError as exc:
                if "w ≤ 0" in str(exc):
                    raise ValueError(
                        "Não foi possível combinar essas imagens nesta projeção. "
                        "Tente uma sequência menor ou com menos variação de perspectiva."
                    ) from exc
                raise
            rgb8 = np.round(np.clip(panorama, 0.0, 1.0) * 255.0).astype(np.uint8)
            bgr8 = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".png", bgr8)
            if not ok:
                raise RuntimeError("Não foi possível codificar o panorama em PNG.")
            png = encoded.tobytes()
            filename = _result_filename(
                uploads, blend, bands, fields.get("gain") == "on")
            with self.server.result_lock:
                output_path = _next_result_path(filename)
                output_path.write_bytes(png)
                self.server.latest_png = png
                self.server.latest_filename = output_path.name
            message = (f"{panorama.shape[1]} × {panorama.shape[0]} px · "
                       f"{registered} de {len(images)} imagens no panorama · "
                       f"referência: imagem {registration.ref_index + 1} · "
                       f"salvo em img/results/{output_path.name}")
            if registered < len(images):
                message += "; imagens sem conexão com o panorama foram ignoradas"
            self._json(200, {"message": message, "filename": output_path.name})
        except (ValueError, OSError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"Falha ao processar as imagens: {exc}"})

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[{self.log_date_time_string()}] {fmt % args}")


class PanoramaServer(ThreadingHTTPServer):
    daemon_threads = True
    latest_png: bytes | None = None
    latest_filename: str | None = None

    def __init__(self, address: tuple[str, int]):
        super().__init__(address, PanoramaHandler)
        self.result_lock = threading.Lock()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interface local para gerar panoramas")
    parser.add_argument("--host", default="127.0.0.1", help="endereço local (padrão: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="porta HTTP (padrão: 8000)")
    args = parser.parse_args()
    server = PanoramaServer((args.host, args.port))
    print(f"Interface pronta em http://{args.host}:{args.port} (Ctrl+C para encerrar)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nEncerrando interface.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
