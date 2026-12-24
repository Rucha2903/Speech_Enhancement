# AI-Based Speech Enhancement

A local Streamlit demo that uses a pretrained DeepFilterNet model to reduce noise in uploaded speech recordings.

## Windows setup

1. Install 64-bit Python 3.10 or 3.11.
2. Open PowerShell in this folder.
3. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

5. Start the app:

```powershell
streamlit run app.py
```

The app opens in your browser. Upload a WAV, FLAC, or OGG speech recording and click **Enhance speech**.

## Notes

- This uses a pretrained DeepFilterNet model; it does not train a U-Net.
- The first enhancement may take longer because model weights may need to download.
- For a research submission, describe the implemented model accurately and report measured results from your own test audio. Do not claim U-Net training or performance unless you actually implement and evaluate it.
