# Panorama Stitching

## Interface local

Instale as dependências do projeto e inicie a interface:

```bash
python3 -m pip install -r requirements.txt
python3 app.py
```

Abra <http://127.0.0.1:8000>, selecione duas ou mais imagens com áreas sobrepostas,
escolha o blending e a correção de exposição e clique em **Gerar panorama**. A imagem
final aparece na página e pode ser baixada em PNG. Pressione `Ctrl+C` no terminal para
encerrar o servidor local.

Para escolher outra porta, use `python3 app.py --port 8080`.

## Linha de comando

Também é possível usar o pipeline diretamente:

```bash
python3 main.py pasta/com/imagens --blend multiband --gain --out panorama.png
```
