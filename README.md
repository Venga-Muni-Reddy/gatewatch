# GateWatch — automated gate log

A web version of an automated security-surveillance gate. Upload a photo taken at a gate;
the app recognises the person against a small registered list, reads the vehicle number
plate if one is in the picture, and logs the entry with the name (or **Unknown**), the plate
and the date and time. The log sits in a clean table on the same page.

Everything runs in the browser. No server, no database, no API keys: face recognition runs
on TensorFlow.js (face-api.js) and plate reading runs on Tesseract.js. Photos and logs stay
in the visitor's own browser storage.

Live: https://venga-muni-reddy.github.io/gatewatch/

## What it does

| Feature | What it solves |
| --- | --- |
| Gate photo upload (tap or drag and drop) | A guard photographs whoever is at the gate; no webcam wiring or desktop app |
| Face recognition against a registered list | Tells a known person from a stranger without a register book |
| Match percentage shown | Shows how sure the match is, so a weak match is visible |
| Number plate reading (OCR) | Captures the vehicle without typing it in |
| Automatic entry log with date and time | Replaces the paper register and the Excel file |
| Inline plate correction | OCR is imperfect; a wrong plate can be fixed in the row |
| Search the log | Find a person or vehicle in seconds |
| CSV export | Hands the day's entries to a spreadsheet or an audit |
| Delete one entry / clear the log | Removes a mistaken entry |
| Register people with a name and a photo | Builds the small face list the gate checks against |
| Storage in the browser | The log survives a reload without a backend |

## Stack

- **Face detection and recognition:** face-api.js 0.22 (TensorFlow.js) with the Tiny Face
  Detector, 68-point landmarks and a 128-value face descriptor per person. A descriptor is
  compared with the registered list by Euclidean distance; under 0.5 counts as the same person.
- **Number plate:** Tesseract.js 5 OCR, then an Indian plate pattern
  (`SS RR LLL NNNN`), with a second pass over the lower half of the frame if the first pass
  finds nothing.
- **Front end:** plain HTML, CSS and JavaScript. No build step, no framework.
- **Hosting:** GitHub Pages (static, free).

## Run it locally

```bash
git clone https://github.com/Venga-Muni-Reddy/gatewatch.git
cd gatewatch
python3 -m http.server 8000
# open http://localhost:8000
```

The first load downloads the face models from `models/` and the OCR engine from a CDN, so the
page needs a network connection the first time.

## How to test it

1. Open the live URL. Wait for "loading models…" to disappear in the header.
2. Go to **People**, type a name, choose a clear front-facing photo of that person, press **Register**.
3. Back on **Gate**, upload another photo of the same person. The result card shows the name and a match score.
4. Upload a photo of someone who is not registered: the name reads **Unknown**.
5. Upload a photo of a vehicle with a visible plate: the plate appears in the log row.
6. Check the entry log: photo, name, plate and time, newest first.
7. Type in the search box to filter, press **Export CSV** to download the log, and use **×** to delete a row.

## Privacy

Photos are resized and processed inside the browser. Only a 96×96 thumbnail and the face
descriptor are kept, in `localStorage`; nothing is uploaded to a server.
