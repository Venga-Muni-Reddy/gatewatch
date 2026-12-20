/* GateWatch — automated gate log
 * Everything runs in the browser: face recognition (face-api.js / TensorFlow.js)
 * and number-plate reading (Tesseract.js OCR). Photos and logs stay in localStorage.
 */
(function () {
  'use strict';

  var PEOPLE_KEY = 'gatewatch.people.v1';
  var LOG_KEY = 'gatewatch.log.v1';
  var MAX_LOG = 300;
  var MATCH_THRESHOLD = 0.5; // face-api distance; below this it is the same person
  var TESSERACT_CDN = 'https://cdn.jsdelivr.net/npm/tesseract.js@5.1.1/dist/';
  var TESS_CORE_CDN = 'https://cdn.jsdelivr.net/npm/tesseract.js-core@5.1.0';
  var TESS_LANG_PATH = 'https://tessdata.projectnaptha.com/4.0.0';

  var SILHOUETTE = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96"><rect width="96" height="96" fill="#eef1f4"/>' +
    '<circle cx="48" cy="38" r="16" fill="#c3cad4"/><path d="M16 88c3-18 15-27 32-27s29 9 32 27z" fill="#c3cad4"/></svg>'
  );

  var state = {
    people: [],
    log: [],
    ready: false,
    busy: false,
    worker: null
  };

  var $ = function (sel) { return document.querySelector(sel); };

  /* ---------------- storage ---------------- */

  function readStore(key) {
    try {
      var raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : [];
    } catch (e) {
      return [];
    }
  }

  function writeStore(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (e) {
      setStatus('#gateStatus', 'This browser storage is full. Clear some log entries.', 'warn');
    }
  }

  /* ---------------- small helpers ---------------- */

  function uid() {
    return Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function fmtTime(ts) {
    return new Date(ts).toLocaleString('en-IN', {
      day: '2-digit', month: 'short', year: 'numeric',
      hour: '2-digit', minute: '2-digit'
    });
  }

  function setStatus(sel, text, kind) {
    var el = $(sel);
    if (!el) return;
    el.textContent = text || '';
    el.className = 'status' + (text ? '' : ' hidden') + (kind ? ' ' + kind : '') + (kind === 'busy' ? ' busy' : '');
  }

  function fileToImage(file, maxSide) {
    maxSide = maxSide || 1400;
    return new Promise(function (resolve, reject) {
      var url = URL.createObjectURL(file);
      var img = new Image();
      img.onload = function () {
        URL.revokeObjectURL(url);
        var scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
        if (scale === 1) return resolve(img);
        var canvas = document.createElement('canvas');
        canvas.width = Math.round(img.naturalWidth * scale);
        canvas.height = Math.round(img.naturalHeight * scale);
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        var scaled = new Image();
        scaled.onload = function () { resolve(scaled); };
        scaled.onerror = function () { reject(new Error('Could not read that image')); };
        scaled.src = canvas.toDataURL('image/jpeg', 0.92);
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error('Could not read that image'));
      };
      img.src = url;
    });
  }

  function cropThumb(source, box, size) {
    size = size || 96;
    var canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    var ctx = canvas.getContext('2d');
    if (!box) {
      var side = Math.min(source.naturalWidth || source.width, source.naturalHeight || source.height);
      var sx = ((source.naturalWidth || source.width) - side) / 2;
      var sy = ((source.naturalHeight || source.height) - side) / 2;
      ctx.drawImage(source, sx, sy, side, side, 0, 0, size, size);
      return canvas.toDataURL('image/jpeg', 0.7);
    }
    var pad = 0.4;
    var w = box.width * (1 + pad);
    var h = box.height * (1 + pad);
    var cx = box.x + box.width / 2;
    var cy = box.y + box.height / 2;
    ctx.drawImage(source, cx - w / 2, cy - h / 2, w, h, 0, 0, size, size);
    return canvas.toDataURL('image/jpeg', 0.72);
  }

  function scoreFromDistance(d) {
    // A match only gets logged under 0.5 distance, so map that range to 99..60%
    var pct = Math.round(100 - (d - 0.15) * (40 / 0.35));
    return Math.max(55, Math.min(99, pct));
  }

  /* ---------------- models ---------------- */

  function initModels() {
    var url = './models';
    return faceapi.nets.tinyFaceDetector.loadFromUri(url)
      .then(function () { return faceapi.nets.faceLandmark68Net.loadFromUri(url); })
      .then(function () { return faceapi.nets.faceRecognitionNet.loadFromUri(url); })
      .then(function () {
        state.ready = true;
        var el = $('#modelState');
        if (el) {
          el.className = 'model-state ready';
          el.textContent = '';
        }
      })
      .catch(function (err) {
        console.error(err);
        var el = $('#modelState');
        if (el) el.textContent = 'models failed to load';
      });
  }

  // The tiny face detector can miss a face at one input size and find it at another,
  // so try a few sizes before deciding there is no face in the photo.
  var DETECT_ATTEMPTS = [
    { inputSize: 512, scoreThreshold: 0.35 },
    { inputSize: 320, scoreThreshold: 0.25 },
    { inputSize: 608, scoreThreshold: 0.25 }
  ];

  function detectFaces(img) {
    var index = 0;
    function attempt() {
      if (index >= DETECT_ATTEMPTS.length) return Promise.resolve([]);
      var opts = new faceapi.TinyFaceDetectorOptions(DETECT_ATTEMPTS[index++]);
      return Promise.resolve(faceapi.detectAllFaces(img, opts).withFaceLandmarks().withFaceDescriptors())
        .then(function (results) {
          return results.length ? results : attempt();
        });
    }
    return attempt();
  }

  function matchPerson(descriptor) {
    var best = null;
    state.people.forEach(function (person) {
      var d = faceapi.euclideanDistance(descriptor, person.descriptor);
      if (!best || d < best.distance) best = { person: person, distance: d };
    });
    if (best && best.distance <= MATCH_THRESHOLD) {
      return { name: best.person.name, distance: best.distance };
    }
    return null;
  }

  /* ---------------- number plate ---------------- */

  function getWorker() {
    if (state.worker) return state.worker;
    state.worker = Tesseract.createWorker('eng', 1, {
      workerPath: TESSERACT_CDN + 'worker.min.js',
      corePath: TESS_CORE_CDN,
      langPath: TESS_LANG_PATH
    }).then(function (worker) {
      return worker.setParameters({
        tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
      }).then(function () { return worker; });
    });
    return state.worker;
  }

  function imageToCanvas(img, sx, sy, sw, sh, maxWidth) {
    var scale = Math.min(1, maxWidth / sw);
    var canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(sw * scale));
    canvas.height = Math.max(1, Math.round(sh * scale));
    canvas.getContext('2d').drawImage(img, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
    return canvas;
  }

  function ocrCanvas(canvas) {
    return getWorker().then(function (worker) {
      return worker.recognize(canvas);
    }).then(function (result) {
      return (result && result.data && result.data.text) || '';
    });
  }

  function extractPlate(rawText) {
    var text = String(rawText || '')
      .toUpperCase()
      .replace(/[^A-Z0-9\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim();
    if (!text) return '';

    // Indian plate: state code, RTO number, series letters, 4 digits
    var indian = text.match(/\b([A-Z]{2})\s?([0-9]{1,2})\s?([A-Z]{1,3})\s?([0-9]{4})\b/);
    if (indian) return indian[1] + indian[2] + indian[3] + indian[4];

    // any other plate-like token: 5-11 characters with letters and digits
    var tokens = text.split(' ');
    for (var i = 0; i < tokens.length; i++) {
      var t = tokens[i];
      if (!/^[A-Z0-9]{6,10}$/.test(t)) continue;
      var digits = (t.match(/[0-9]/g) || []).length;
      var letters = (t.match(/[A-Z]/g) || []).length;
      if (digits >= 2 && letters >= 2) return t;
    }
    return '';
  }

  function readPlate(img) {
    var width = img.naturalWidth || img.width;
    var height = img.naturalHeight || img.height;
    return ocrCanvas(imageToCanvas(img, 0, 0, width, height, 1200))
      .then(function (text) {
        var plate = extractPlate(text);
        if (plate) return plate;
        // second pass on the lower half of the frame, where plates usually are
        var sy = Math.round(height * 0.5);
        return ocrCanvas(imageToCanvas(img, 0, sy, width, height - sy, 1200))
          .then(function (lower) { return extractPlate(lower); });
      });
  }

  /* ---------------- gate check ---------------- */

  function handleGateFile(file) {
    if (!file || state.busy) return;
    if (!state.ready) {
      setStatus('#gateStatus', 'Models are still loading. Try again in a few seconds.', 'warn');
      return;
    }
    state.busy = true;
    hideResult();
    setStatus('#gateStatus', 'Reading the photo…', 'busy');

    var img;
    fileToImage(file)
      .then(function (image) {
        img = image;
        return Promise.resolve(detectFaces(img)).catch(function (err) {
          console.warn('face detection failed', err);
          return [];
        });
      })
      .then(function (detections) {
        var best = null;
        detections.forEach(function (det) {
          var match = matchPerson(det.descriptor);
          var distance = match ? match.distance : 1;
          if (!best || distance < best.distance) best = { det: det, match: match, distance: distance };
        });

        var faceBox = best ? best.det.detection.box : null;
        var thumb = cropThumb(img, faceBox);
        setStatus('#gateStatus', 'Reading the number plate…', 'busy');

        return readPlate(img).then(function (plate) {
          if (!faceBox && !plate) {
            setStatus('#gateStatus', 'No face or plate found. Try a clearer, closer photo.', 'warn');
            return;
          }
          var match = best && best.match ? best.match : null;
          var entry = {
            id: uid(),
            name: match ? match.name : 'Unknown',
            confidence: match ? scoreFromDistance(match.distance) : 0,
            plate: plate || '',
            thumb: thumb,
            ts: Date.now(),
            faces: detections.length
          };
          state.log.unshift(entry);
          if (state.log.length > MAX_LOG) state.log.length = MAX_LOG;
          writeStore(LOG_KEY, state.log);
          renderLog();
          showResult(entry);
          setStatus('#gateStatus', '');
        });
      })
      .catch(function (err) {
        console.error(err);
        setStatus('#gateStatus', err.message || 'Something went wrong reading that photo.', 'warn');
      })
      .then(function () {
        state.busy = false;
        var input = $('#gateFile');
        if (input) input.value = '';
      });
  }

  function hideResult() {
    var el = $('#result');
    el.className = 'card result hidden';
    el.textContent = '';
  }

  function showResult(entry) {
    var el = $('#result');
    el.textContent = '';
    el.className = 'card result';

    var img = document.createElement('img');
    img.className = 'result-face';
    img.alt = entry.name;
    img.src = entry.thumb;
    el.appendChild(img);

    var main = document.createElement('div');
    main.className = 'result-main';

    var nameRow = document.createElement('div');
    nameRow.className = 'result-name';
    nameRow.appendChild(document.createTextNode(entry.name));
    var chip = document.createElement('span');
    chip.className = 'chip' + (entry.name === 'Unknown' ? ' unknown' : '');
    chip.textContent = entry.name === 'Unknown' ? 'NOT RECOGNISED' : 'MATCH ' + entry.confidence + '%';
    nameRow.appendChild(chip);
    main.appendChild(nameRow);

    var meta = document.createElement('div');
    meta.className = 'result-meta';
    var plate = document.createElement('span');
    plate.innerHTML = 'Plate <b></b>';
    plate.querySelector('b').textContent = entry.plate || 'not read';
    meta.appendChild(plate);
    var time = document.createElement('span');
    time.innerHTML = 'Logged <b></b>';
    time.querySelector('b').textContent = fmtTime(entry.ts);
    meta.appendChild(time);
    if (entry.faces > 1) {
      var faces = document.createElement('span');
      faces.textContent = entry.faces + ' faces in frame';
      meta.appendChild(faces);
    }
    main.appendChild(meta);
    el.appendChild(main);
  }

  /* ---------------- log table ---------------- */

  function renderLog() {
    var query = ($('#search').value || '').trim().toLowerCase();
    var body = $('#logBody');
    body.textContent = '';

    var rows = state.log.filter(function (entry) {
      if (!query) return true;
      return entry.name.toLowerCase().indexOf(query) !== -1 ||
        (entry.plate || '').toLowerCase().indexOf(query) !== -1;
    });

    rows.forEach(function (entry) {
      var tr = document.createElement('tr');

      var tdPhoto = document.createElement('td');
      var thumb = document.createElement('img');
      thumb.className = 'thumb';
      thumb.src = entry.thumb;
      thumb.alt = entry.name;
      tdPhoto.appendChild(thumb);
      tr.appendChild(tdPhoto);

      var tdName = document.createElement('td');
      var name = document.createElement('span');
      name.className = 'cell-name';
      name.textContent = entry.name;
      if (entry.name !== 'Unknown') {
        var conf = document.createElement('span');
        conf.className = 'conf' + (entry.confidence < 45 ? ' low' : '');
        conf.textContent = entry.confidence + '% match';
        name.appendChild(conf);
      }
      tdName.appendChild(name);
      tr.appendChild(tdName);

      var tdPlate = document.createElement('td');
      var plateInput = document.createElement('input');
      plateInput.className = 'plate-input';
      plateInput.value = entry.plate || '';
      plateInput.placeholder = 'add plate';
      plateInput.setAttribute('aria-label', 'Plate for ' + entry.name);
      plateInput.addEventListener('change', function () {
        entry.plate = plateInput.value.toUpperCase().replace(/[^A-Z0-9 ]/g, '').trim();
        plateInput.value = entry.plate;
        writeStore(LOG_KEY, state.log);
      });
      tdPlate.appendChild(plateInput);
      tr.appendChild(tdPlate);

      var tdTime = document.createElement('td');
      tdTime.className = 'time-cell';
      tdTime.textContent = fmtTime(entry.ts);
      tr.appendChild(tdTime);

      var tdDel = document.createElement('td');
      var del = document.createElement('button');
      del.className = 'icon-btn';
      del.type = 'button';
      del.title = 'Delete entry';
      del.setAttribute('aria-label', 'Delete entry for ' + entry.name);
      del.textContent = '\u00d7';
      del.addEventListener('click', function () {
        state.log = state.log.filter(function (e) { return e.id !== entry.id; });
        writeStore(LOG_KEY, state.log);
        renderLog();
      });
      tdDel.appendChild(del);
      tr.appendChild(tdDel);

      body.appendChild(tr);
    });

    var empty = $('#logEmpty');
    if (rows.length === 0) {
      empty.textContent = state.log.length === 0
        ? 'No entries yet. Upload a gate photo to start the log.'
        : 'No entries match that search.';
      empty.classList.remove('hidden');
    } else {
      empty.classList.add('hidden');
    }
  }

  function exportCsv() {
    if (!state.log.length) return;
    var rows = [['Name', 'Match %', 'Plate', 'Date and time']];
    state.log.forEach(function (entry) {
      rows.push([
        entry.name,
        entry.name === 'Unknown' ? '' : String(entry.confidence),
        entry.plate || '',
        fmtTime(entry.ts)
      ]);
    });
    var csv = rows.map(function (row) {
      return row.map(function (cell) {
        return '"' + String(cell).replace(/"/g, '""') + '"';
      }).join(',');
    }).join('\r\n');
    var blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    var link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = 'gate-log-' + new Date().toISOString().slice(0, 10) + '.csv';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 1000);
  }

  /* ---------------- people ---------------- */

  function renderPeople() {
    var list = $('#peopleList');
    list.textContent = '';
    state.people.forEach(function (person) {
      var card = document.createElement('div');
      card.className = 'person';

      var img = document.createElement('img');
      img.src = person.thumb;
      img.alt = person.name;
      card.appendChild(img);

      var name = document.createElement('span');
      name.className = 'person-name';
      name.textContent = person.name;
      card.appendChild(name);

      var del = document.createElement('button');
      del.className = 'icon-btn';
      del.type = 'button';
      del.title = 'Remove person';
      del.setAttribute('aria-label', 'Remove ' + person.name);
      del.textContent = '\u00d7';
      del.addEventListener('click', function () {
        state.people = state.people.filter(function (p) { return p.id !== person.id; });
        writeStore(PEOPLE_KEY, state.people);
        renderPeople();
      });
      card.appendChild(del);

      list.appendChild(card);
    });

    var count = $('#peopleCount');
    count.textContent = state.people.length ? '(' + state.people.length + ')' : '';
    $('#peopleEmpty').classList.toggle('hidden', state.people.length > 0);
  }

  function registerPerson(name, file) {
    if (!state.ready) {
      setStatus('#personStatus', 'Models are still loading. Try again in a few seconds.', 'warn');
      return Promise.resolve(false);
    }
    setStatus('#personStatus', 'Reading the face…', 'busy');
    var img;
    return fileToImage(file, 1000)
      .then(function (image) {
        img = image;
        return detectFaces(img);
      })
      .then(function (detections) {
        if (!detections.length) throw new Error('No face found in that photo. Use a clear, front-facing photo.');
        var best = detections.reduce(function (a, b) {
          var areaA = a.detection.box.width * a.detection.box.height;
          var areaB = b.detection.box.width * b.detection.box.height;
          return areaB > areaA ? b : a;
        });
        state.people.push({
          id: uid(),
          name: name,
          descriptor: Array.prototype.slice.call(best.descriptor),
          thumb: cropThumb(img, best.detection.box),
          ts: Date.now()
        });
        writeStore(PEOPLE_KEY, state.people);
        renderPeople();
        setStatus('#personStatus', name + ' registered.');
        return true;
      })
      .catch(function (err) {
        setStatus('#personStatus', err.message || 'Could not register that photo.', 'warn');
        return false;
      });
  }

  /* ---------------- wiring ---------------- */

  function switchView(view) {
    document.querySelectorAll('.tab').forEach(function (tab) {
      tab.classList.toggle('is-active', tab.dataset.view === view);
    });
    document.querySelectorAll('.view').forEach(function (section) {
      section.classList.toggle('is-active', section.id === 'view-' + view);
    });
  }

  function init() {
    state.people = readStore(PEOPLE_KEY);
    state.log = readStore(LOG_KEY);
    renderPeople();
    renderLog();
    initModels();

    document.querySelectorAll('.tab').forEach(function (tab) {
      tab.addEventListener('click', function () { switchView(tab.dataset.view); });
    });

    $('#gateFile').addEventListener('change', function (e) {
      if (e.target.files && e.target.files[0]) handleGateFile(e.target.files[0]);
    });

    var drop = $('#drop');
    ['dragenter', 'dragover'].forEach(function (type) {
      drop.addEventListener(type, function (e) {
        e.preventDefault();
        drop.classList.add('is-over');
      });
    });
    ['dragleave', 'drop'].forEach(function (type) {
      drop.addEventListener(type, function (e) {
        e.preventDefault();
        drop.classList.remove('is-over');
      });
    });
    drop.addEventListener('drop', function (e) {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleGateFile(e.dataTransfer.files[0]);
      }
    });

    $('#search').addEventListener('input', renderLog);
    $('#exportBtn').addEventListener('click', exportCsv);
    $('#clearBtn').addEventListener('click', function () {
      if (!state.log.length) return;
      if (!window.confirm('Delete all ' + state.log.length + ' log entries?')) return;
      state.log = [];
      writeStore(LOG_KEY, state.log);
      renderLog();
    });

    var personFile = $('#personFile');
    var chosenFile = null;
    personFile.addEventListener('change', function (e) {
      chosenFile = e.target.files && e.target.files[0] ? e.target.files[0] : null;
      var label = $('#personFileLabel');
      label.textContent = chosenFile ? chosenFile.name : 'Choose photo';
      label.parentElement.classList.toggle('has-file', !!chosenFile);
    });

    $('#personForm').addEventListener('submit', function (e) {
      e.preventDefault();
      var name = $('#personName').value.trim();
      if (!name) return;
      if (!chosenFile) {
        setStatus('#personStatus', 'Choose a photo of this person first.', 'warn');
        return;
      }
      var button = e.target.querySelector('button[type="submit"]');
      button.disabled = true;
      registerPerson(name, chosenFile).then(function (ok) {
        button.disabled = false;
        if (ok) {
          $('#personName').value = '';
          personFile.value = '';
          chosenFile = null;
          $('#personFileLabel').textContent = 'Choose photo';
          $('#personFileLabel').parentElement.classList.remove('has-file');
        }
      });
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }

  // exposed for the smoke test page
  window.GateWatch = {
    extractPlate: extractPlate,
    scoreFromDistance: scoreFromDistance
  };
})();
