(function () {
  'use strict';

  /* ── DOM refs ─────────────────────────────────────────────── */
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const previewImg = document.getElementById('previewImg');
  const previewPH = document.getElementById('previewPlaceholder');
  const fileInfo = document.getElementById('fileInfo');
  const fileName = document.getElementById('fileName');
  const fileSize = document.getElementById('fileSize');
  const btnAnalyze = document.getElementById('btnAnalyze');
  const statusBar = document.getElementById('statusBar');
  const statusText = document.getElementById('statusText');
  const resultCard = document.getElementById('resultCard');
  const resultHeader = document.getElementById('resultHeader');
  const resultBadge = document.getElementById('resultBadge');
  const resViName = document.getElementById('resViName');
  const resEnName = document.getElementById('resEnName');
  const resConfidence = document.getElementById('resConfidence');
  const confBarFill = document.getElementById('confBarFill');
  const probList = document.getElementById('probList');
  const resNote = document.getElementById('resNote');
  const errorCard = document.getElementById('errorCard');
  const errorMsg = document.getElementById('errorMsg');

  // Disease info
  const diseaseInfo = document.getElementById('diseaseInfo');
  const blockDescription = document.getElementById('blockDescription');
  const blockSymptoms = document.getElementById('blockSymptoms');
  const blockRisk = document.getElementById('blockRisk');
  const blockStaging = document.getElementById('blockStaging');
  const resDescription = document.getElementById('resDescription');
  const resSymptoms = document.getElementById('resSymptoms');
  const resRiskFactors = document.getElementById('resRiskFactors');
  const resStaging = document.getElementById('resStaging');

  let selectedFile = null;

  /* ── Helpers ──────────────────────────────────────────────── */
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  }

  function hide(...els) { els.forEach(el => { if (el) el.style.display = 'none'; }); }
  function show(el, display) { if (el) { el.style.display = display || ''; el.hidden = false; } }

  /* ── Load preview ─────────────────────────────────────────── */
  function loadFile(file) {
    const allowed = ['image/jpeg', 'image/png'];
    if (!allowed.includes(file.type)) {
      showError('Chỉ hỗ trợ định dạng JPG và PNG.');
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError('File vượt quá giới hạn 10 MB.');
      return;
    }

    selectedFile = file;
    hide(errorCard, resultCard, statusBar);

    const reader = new FileReader();
    reader.onload = e => {
      previewImg.src = e.target.result;
      hide(previewPH);
      show(previewImg);
    };
    reader.readAsDataURL(file);

    fileName.textContent = file.name;
    fileSize.textContent = formatBytes(file.size);
    show(fileInfo, 'flex');

    btnAnalyze.disabled = false;
  }

  /* ── Drag & drop ──────────────────────────────────────────── */
  dropzone.addEventListener('dragover', e => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
  });
  dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('drag-over');
  });
  dropzone.addEventListener('drop', e => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) loadFile(file);
  });
  dropzone.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', () => {
    if (fileInput.files[0]) loadFile(fileInput.files[0]);
  });

  /* ── Error display ────────────────────────────────────────── */
  function showError(msg) {
    errorMsg.textContent = msg;
    show(errorCard, 'flex');
    hide(resultCard, statusBar);
  }

  /* ── Analyze ──────────────────────────────────────────────── */
  btnAnalyze.addEventListener('click', async () => {
    if (!selectedFile) return;

    hide(resultCard, errorCard);
    btnAnalyze.disabled = true;
    statusText.textContent = 'Đang tải ảnh lên máy chủ…';
    show(statusBar, 'flex');

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      statusText.textContent = 'Đang chạy mô hình CNN…';

      const resp = await fetch('/predict', { method: 'POST', body: formData });
      const data = await resp.json();

      hide(statusBar);
      btnAnalyze.disabled = false;

      if (!resp.ok || data.error) {
        showError(data.error || 'Lỗi không xác định từ máy chủ.');
        return;
      }

      renderResult(data);
    } catch (err) {
      hide(statusBar);
      btnAnalyze.disabled = false;
      showError('Không thể kết nối đến máy chủ. Vui lòng thử lại.');
    }
  });

  /* ── Render result ────────────────────────────────────────── */
  function renderResult(data) {
    const type = data.result_type;

    // Header badge
    resultHeader.className = 'result-header ' + type;
    resultBadge.className = 'result-badge ' + type;

    resViName.textContent = data.label_vi;
    resEnName.textContent = data.label_en;
    resConfidence.textContent = data.confidence.toFixed(1) + '%';
    resNote.textContent = data.note;

    // Confidence bar
    confBarFill.style.width = '0%';
    requestAnimationFrame(() => {
      setTimeout(() => {
        confBarFill.style.width = Math.min(data.confidence, 100) + '%';
      }, 80);
    });

    // Probability distribution (lung only)
    probList.innerHTML = '';
    const sorted = [...data.all_probs].sort((a, b) => b.prob - a.prob);
    sorted.forEach((item, idx) => {
      const isTop = idx === 0;
      const div = document.createElement('div');
      div.className = 'prob-item';
      div.innerHTML =
        '<span class="prob-name" title="' + item.label_vi + '">' + item.label_vi + '</span>' +
        '<div class="prob-bar-bg">' +
        '<div class="prob-bar-fill' + (isTop ? ' top' : '') + '" style="width:0%" data-w="' + Math.min(item.prob, 100) + '"></div>' +
        '</div>' +
        '<span class="prob-pct' + (isTop ? ' top' : '') + '">' + item.prob.toFixed(1) + '%</span>';
      probList.appendChild(div);
    });

    // Animate bars
    requestAnimationFrame(() => {
      setTimeout(() => {
        probList.querySelectorAll('.prob-bar-fill').forEach(bar => {
          bar.style.width = bar.dataset.w + '%';
        });
      }, 120);
    });

    // ── Disease info ──────────────────────────────────────────
    if (data.description) {
      resDescription.textContent = data.description;
      show(blockDescription);
    } else {
      hide(blockDescription);
    }

    // Symptoms
    if (data.symptoms && data.symptoms.length > 0) {
      resSymptoms.innerHTML = '';
      data.symptoms.forEach(s => {
        const li = document.createElement('li');
        li.textContent = s;
        resSymptoms.appendChild(li);
      });
      show(blockSymptoms);
    } else {
      hide(blockSymptoms);
    }

    // Risk factors
    if (data.risk_factors && data.risk_factors.length > 0) {
      resRiskFactors.innerHTML = '';
      data.risk_factors.forEach(r => {
        const li = document.createElement('li');
        li.textContent = r;
        resRiskFactors.appendChild(li);
      });
      show(blockRisk);
    } else {
      hide(blockRisk);
    }

    // Staging
    if (data.staging) {
      resStaging.textContent = data.staging;
      show(blockStaging);
    } else {
      hide(blockStaging);
    }

    // Show disease info section if any content
    if (data.description || (data.symptoms && data.symptoms.length) || (data.risk_factors && data.risk_factors.length) || data.staging) {
      show(diseaseInfo);
    } else {
      hide(diseaseInfo);
    }

    show(resultCard);
  }

})();