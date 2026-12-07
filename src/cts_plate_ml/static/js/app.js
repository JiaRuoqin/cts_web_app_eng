(() => {
  'use strict';

  const state = {
    uploadId: null, matrix: null, wells: [], selected: new Set(),
    predictions: [], savedCsv: null, focusedWell: null, charts: {}
  };
  const $ = id => document.getElementById(id);
  const matrixName = value => value === 'serum' ? 'Bovine serum' : 'Water';
  const wellMap = () => new Map(state.wells.map(well => [well.well_order, well]));
  const predictionMap = () => new Map(state.predictions.map(item => [item.well_order, item]));
  const formatConcentration = value => `${Number(value).toFixed(2)} µM`;
  const chartNames = {map: '36-well-map', profile: 'concentration-by-well', feature: 'color-feature-by-well'};
  let exportRequest = 0;

  function message(value, error = false) {
    $('message').textContent = value;
    $('message').classList.toggle('error', error);
  }

  function busy(value) {
    $('loading-text').textContent = value;
    $('loading').hidden = false;
  }

  function idle() { $('loading').hidden = true; }

  function clearPrediction() {
    state.predictions = [];
    state.savedCsv = null;
    state.focusedWell = null;
    $('results').hidden = true;
    $('analysis').hidden = true;
    $('figure-view').disabled = true;
    document.body.classList.remove('figure-mode');
    $('figure-view').setAttribute('aria-pressed', 'false');
    $('figure-view').textContent = 'Figure view';
    for (const chart of Object.values(state.charts)) chart.clear();
    updateSelection();
  }

  function reset() {
    state.uploadId = null;
    state.matrix = null;
    state.wells = [];
    state.selected.clear();
    clearPrediction();
    $('plate').hidden = true;
    $('empty-preview').hidden = false;
    $('download-review').hidden = true;
    $('download-review').removeAttribute('href');
    $('markers').replaceChildren();
    $('boxes').replaceChildren();
    updateSelection();
  }

  function updateSelection() {
    $('current-matrix').textContent = matrixName($('matrix').value);
    $('total-wells').textContent = `${state.wells.length}/36`;
    $('selected-wells').textContent = String(state.selected.size);
    $('select-all').disabled = !state.uploadId;
    $('clear').disabled = !state.uploadId || state.selected.size === 0;
    $('predict').disabled = !state.uploadId || state.selected.size === 0;
    $('download').disabled = !state.savedCsv;
    for (const marker of $('markers').children) {
      const well = Number(marker.dataset.well);
      marker.classList.toggle('selected', state.selected.has(well));
      marker.classList.toggle('focused', state.focusedWell === well);
      marker.setAttribute('aria-pressed', String(state.selected.has(well)));
    }
    for (const box of $('boxes').children) {
      const well = Number(box.dataset.well);
      box.classList.toggle('selected', state.selected.has(well));
      box.classList.toggle('focused', state.focusedWell === well);
    }
  }

  async function checked(response) {
    if (response.ok) return response;
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || `Request failed (${response.status})`);
  }

  async function loadExports() {
    const requestId = ++exportRequest;
    const list = $('history-list');
    const refresh = $('history-refresh');
    const status = $('history-status');
    refresh.disabled = true;
    refresh.textContent = 'Refreshing…';
    status.classList.remove('error');
    status.textContent = 'Checking saved CSVs…';
    try {
      const response = await checked(await fetch('/api/exports', {cache: 'no-store'}));
      const data = await response.json();
      if (requestId !== exportRequest) return;
      if (state.savedCsv && !data.files.some(file => file.id === state.savedCsv.id)) {
        state.savedCsv = null;
        updateSelection();
      }
      list.replaceChildren();
      const checkedAt = new Date().toLocaleTimeString('en-GB', {hour12: false});
      status.textContent = data.files.length
        ? `Updated ${checkedAt} · ${data.files.length} saved CSV${data.files.length === 1 ? '' : 's'}.`
        : `Updated ${checkedAt} · No saved files.`;
      for (const file of data.files) {
        const row = document.createElement('div'); row.className = 'history-row';
        const info = document.createElement('div'); info.className = 'history-info';
        const name = document.createElement('strong'); name.className = 'history-name';
        name.textContent = file.name;
        const meta = document.createElement('span'); meta.className = 'history-meta';
        meta.textContent = `${matrixName(file.matrix)} · ${file.well_count} wells · ${new Date(file.created_at).toLocaleString('en-GB')}`;
        info.append(name, meta);
        const actions = document.createElement('div'); actions.className = 'history-actions';
        const download = document.createElement('a');
        download.href = `/api/exports/${file.id}`; download.download = file.name;
        download.textContent = 'Download';
        const remove = document.createElement('button'); remove.type = 'button';
        remove.textContent = 'Delete';
        remove.addEventListener('click', async () => {
          if (!window.confirm(`Delete ${file.name}?`)) return;
          remove.disabled = true;
          try {
            await checked(await fetch(`/api/exports/${file.id}`, {method: 'DELETE'}));
            if (state.savedCsv && state.savedCsv.id === file.id) {
              state.savedCsv = null;
              updateSelection();
            }
            await loadExports();
          } catch (error) {
            $('history-status').textContent = error.message;
            remove.disabled = false;
          }
        });
        actions.append(download, remove); row.append(info, actions); list.appendChild(row);
      }
    } catch (error) {
      if (requestId === exportRequest) {
        status.textContent = `Refresh failed: ${error.message}`;
        status.classList.add('error');
      }
    } finally {
      if (requestId === exportRequest) {
        refresh.disabled = false;
        refresh.textContent = 'Refresh list';
      }
    }
  }

  function payload() {
    return {upload_id: state.uploadId, matrix: state.matrix,
      selected_wells: [...state.selected].sort((a, b) => a - b)};
  }

  function updateFileState() {
    $('file-state').textContent = $('photo').files.length ? $('photo').files[0].name : 'JPEG or PNG';
  }

  function focusWell(wellOrder) {
    const item = predictionMap().get(wellOrder);
    if (!item) return;
    state.focusedWell = wellOrder;
    const detection = wellMap().get(wellOrder);
    const focus = $('result-focus');
    focus.replaceChildren();
    const label = document.createElement('span'); label.className = 'focus-label';
    label.textContent = `Well ${wellOrder} · ${matrixName(state.matrix)}`;
    const value = document.createElement('strong'); value.className = 'focus-value';
    value.textContent = formatConcentration(item.predicted_concentration_uM);
    const score = document.createElement('span'); score.className = 'focus-meta';
    score.textContent = `Well detection score: ${Number(detection.confidence).toFixed(3)}`;
    focus.append(label, value, score);
    const features = $('feature-list'); features.replaceChildren();
    for (const [name, amount] of Object.entries(item.features)) {
      const field = document.createElement('span');
      field.textContent = `${name}: ${Number(amount).toFixed(3)}`;
      features.appendChild(field);
    }
    for (const row of $('result-table-body').children) {
      row.classList.toggle('focused', Number(row.dataset.well) === wellOrder);
    }
    updateSelection();
    renderCharts();
  }

  function renderResults() {
    const body = $('result-table-body'); body.replaceChildren();
    const detections = wellMap();
    for (const item of state.predictions) {
      const row = document.createElement('tr'); row.dataset.well = item.well_order;
      const well = document.createElement('td'); well.textContent = String(item.well_order);
      const value = document.createElement('td');
      value.textContent = formatConcentration(item.predicted_concentration_uM);
      const score = document.createElement('td');
      score.textContent = Number(detections.get(item.well_order).confidence).toFixed(3);
      row.append(well, value, score);
      row.addEventListener('click', () => focusWell(item.well_order));
      body.appendChild(row);
    }
    $('result-count').textContent = `${state.predictions.length} of 36 wells predicted`;
    $('results').hidden = false;
    $('analysis').hidden = false;
    $('figure-view').disabled = false;
    initCharts();
    focusWell(state.predictions[0].well_order);
  }

  function initCharts() {
    if (!window.echarts) {
      for (const id of ['map-chart', 'profile-chart', 'feature-chart']) {
        $(id).textContent = 'Charts could not load.';
      }
      return;
    }
    for (const [key, id] of Object.entries({map: 'map-chart', profile: 'profile-chart', feature: 'feature-chart'})) {
      if (state.charts[key]) continue;
      state.charts[key] = window.echarts.init($(id), null, {renderer: 'svg'});
      state.charts[key].on('click', params => {
        if (params.data && params.data.well) focusWell(params.data.well);
      });
    }
    const select = $('feature-select');
    if (!select.options.length) {
      for (const name of Object.keys(state.predictions[0].features)) {
        const option = document.createElement('option'); option.value = name;
        option.textContent = name; select.appendChild(option);
      }
      select.value = 'R/G';
    }
  }

  function commonText() { return {fontFamily: 'Segoe UI, Arial, sans-serif', color: '#334963', fontSize: 15}; }

  function renderCharts() {
    if (!state.charts.map || !state.predictions.length) return;
    const compactMap = $('map-chart').clientWidth < 470;
    const byWell = predictionMap();
    const predicted = state.predictions.map(item => ({
      well: item.well_order,
      value: [5 - Math.floor((item.well_order - 1) / 6), (item.well_order - 1) % 6,
        item.predicted_concentration_uM],
      itemStyle: {borderColor: item.well_order === state.focusedWell ? '#eb8a29' : '#fff',
        borderWidth: item.well_order === state.focusedWell ? 5 : 2},
      label: {color: item.predicted_concentration_uM >= 320 ? '#fff' : '#162c48'}
    }));
    const empty = Array.from({length: 36}, (_, index) => index + 1)
      .filter(well => !byWell.has(well))
      .map(well => ({well, value: [5 - Math.floor((well - 1) / 6), (well - 1) % 6],
        itemStyle: {color: '#e3e9f1', borderColor: '#b9c7d7', borderWidth: 2}}));
    state.charts.map.setOption({
      animation: false, textStyle: commonText(),
      grid: compactMap
        ? {left: 39, right: 19, top: 14, bottom: 35}
        : {left: 64, right: 115, top: 21, bottom: 76},
      xAxis: {type: 'category', data: ['31–36', '25–30', '19–24', '13–18', '7–12', '1–6'],
        axisLine: {show: false}, axisTick: {show: false}, axisLabel: {fontSize: compactMap ? 10 : 13, color: '#53657c'}},
      yAxis: {type: 'category', data: ['Top', '2', '3', '4', '5', 'Bottom'], inverse: true,
        axisLine: {show: false}, axisTick: {show: false}, axisLabel: {fontSize: compactMap ? 10 : 13, color: '#53657c'}},
      visualMap: {type: 'continuous', show: !compactMap, seriesIndex: 0, dimension: 2, min: 0, max: 555.55,
        orient: compactMap ? 'horizontal' : 'vertical', left: compactMap ? 'center' : undefined,
        right: compactMap ? undefined : 0,
        top: compactMap ? undefined : 'middle', bottom: compactMap ? 2 : undefined,
        itemHeight: compactMap ? 12 : 170, itemWidth: compactMap ? 150 : 13,
        text: ['555.55', '0 µM'], textGap: 9, textStyle: {color: '#53657c', fontSize: compactMap ? 10 : 13},
        inRange: {color: ['#e8f2fd', '#9fc6e0', '#4f98ba', '#215789']}},
      tooltip: {formatter: params => params.data && byWell.has(params.data.well)
        ? `Well ${params.data.well}<br>Predicted: ${formatConcentration(params.data.value[2])}`
        : `Well ${params.data.well}<br>Not predicted`},
      series: [
        {type: 'scatter', data: predicted, symbolSize: compactMap ? 25 : 39, label: {show: true,
          formatter: p => String(p.data.well), color: '#162c48', fontSize: compactMap ? 10 : 14, fontWeight: 'bold'}},
        {type: 'scatter', data: empty, symbolSize: compactMap ? 25 : 39, label: {show: true,
          formatter: p => String(p.data.well), color: '#65758b', fontSize: compactMap ? 10 : 14}}
      ]
    }, true);
    const points = state.predictions.map(item => ({well: item.well_order,
      value: [item.well_order, item.predicted_concentration_uM],
      itemStyle: {color: item.well_order === state.focusedWell ? '#e57d2d' : '#327ab5'}}));
    state.charts.profile.setOption({
      animation: false, textStyle: commonText(), grid: {left: 72, right: 28, top: 27, bottom: 61},
      tooltip: {formatter: p => `Well ${p.data.well}<br>Predicted: ${formatConcentration(p.data.value[1])}`},
      xAxis: {type: 'value', min: 1, max: 36, interval: 5, name: 'Well number', nameLocation: 'middle',
        nameGap: 37, axisLabel: {fontSize: 14}},
      yAxis: {type: 'value', min: 0, name: 'Predicted (µM)', nameLocation: 'middle',
        nameGap: 55, axisLabel: {fontSize: 14}, splitLine: {lineStyle: {color: '#e5ebf2'}}},
      series: [{type: 'scatter', data: points, symbolSize: p => p[0] === state.focusedWell ? 16 : 12}]
    }, true);
    renderFeatureChart();
  }

  function renderFeatureChart() {
    if (!state.charts.feature || !state.predictions.length) return;
    const feature = $('feature-select').value;
    const points = state.predictions.map(item => ({well: item.well_order,
      value: [item.well_order, Number(item.features[feature])],
      itemStyle: {color: item.well_order === state.focusedWell ? '#e57d2d' : '#327ab5'}}));
    state.charts.feature.setOption({
      animation: false, textStyle: commonText(), grid: {left: 75, right: 29, top: 24, bottom: 59},
      tooltip: {formatter: p => `Well ${p.data.well}<br>${feature}: ${p.data.value[1].toFixed(3)}`},
      xAxis: {type: 'value', min: 1, max: 36, interval: 5, name: 'Well number', nameLocation: 'middle',
        nameGap: 37, axisLabel: {fontSize: 14}},
      yAxis: {type: 'value', name: feature, nameLocation: 'middle', nameGap: 57,
        scale: true, axisLabel: {fontSize: 14}, splitLine: {lineStyle: {color: '#e5ebf2'}}},
      series: [{type: 'scatter', data: points, symbolSize: p => p[0] === state.focusedWell ? 16 : 12}]
    }, true);
  }

  for (const id of ['matrix', 'orientation', 'photo']) {
    $(id).addEventListener('change', () => {
      reset(); updateFileState();
      message(id === 'photo' ? 'Image ready.' : 'Settings updated. Click Detect.');
    });
  }
  const zone = $('dropzone');
  zone.addEventListener('dragover', event => { event.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', event => {
    event.preventDefault(); zone.classList.remove('dragover');
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const transfer = new DataTransfer(); transfer.items.add(file);
    $('photo').files = transfer.files;
    $('photo').dispatchEvent(new Event('change'));
  });

  $('upload-form').addEventListener('submit', async event => {
    event.preventDefault();
    if (!$('photo').files.length) { message('Select an image.', true); return; }
    reset();
    $('detect-button').disabled = true; busy('Detecting wells…');
    try {
      const response = await checked(await fetch('/api/upload', {
        method: 'POST', body: new FormData($('upload-form'))}));
      const data = await response.json();
      state.uploadId = data.upload_id; state.matrix = data.matrix; state.wells = data.wells;
      $('plate-image').src = data.image_url;
      const layer = $('markers'); layer.replaceChildren();
      const boxes = $('boxes'); boxes.replaceChildren();
      for (const well of data.wells) {
        const [x1, y1, x2, y2] = well.bbox;
        const box = document.createElement('div');
        box.className = 'well-box'; box.dataset.well = well.well_order;
        box.style.left = `${100 * x1 / data.width}%`;
        box.style.top = `${100 * y1 / data.height}%`;
        box.style.width = `${100 * (x2 - x1) / data.width}%`;
        box.style.height = `${100 * (y2 - y1) / data.height}%`;
        boxes.appendChild(box);
        const marker = document.createElement('button');
        marker.type = 'button'; marker.className = 'well-marker';
        marker.dataset.well = well.well_order; marker.textContent = well.well_order;
        marker.style.left = `${100 * (x1 + x2) / (2 * data.width)}%`;
        marker.style.top = `${100 * (y1 + y2) / (2 * data.height)}%`;
        marker.title = `Well ${well.well_order} · detection score ${Number(well.confidence).toFixed(3)}`;
        marker.setAttribute('aria-label', `Select well ${well.well_order}`);
        marker.addEventListener('click', () => {
          if (state.predictions.length) { focusWell(well.well_order); return; }
          if (state.selected.has(well.well_order)) state.selected.delete(well.well_order);
          else state.selected.add(well.well_order);
          updateSelection();
        });
        layer.appendChild(marker);
      }
      $('empty-preview').hidden = true; $('plate').hidden = false;
      $('download-review').href = data.annotated_image_url;
      $('download-review').hidden = false;
      updateSelection();
      message('36 wells detected. Select wells to predict.');
    } catch (error) { message(error.message, true); }
    finally { idle(); $('detect-button').disabled = false; }
  });

  $('select-all').addEventListener('click', () => {
    clearPrediction();
    state.wells.forEach(well => state.selected.add(well.well_order));
    updateSelection();
  });
  $('clear').addEventListener('click', () => {
    clearPrediction(); state.selected.clear(); updateSelection();
  });
  $('predict').addEventListener('click', async () => {
    $('predict').disabled = true; busy('Predicting concentration…');
    try {
      const response = await checked(await fetch('/api/predict', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload())}));
      const data = await response.json();
      state.predictions = data.results;
      state.savedCsv = data.saved_csv;
      renderResults();
      updateSelection();
      await loadExports();
      message(`${data.results.length} predictions saved.`);
    } catch (error) { message(error.message, true); }
    finally { idle(); updateSelection(); }
  });
  $('download').addEventListener('click', () => {
    if (!state.savedCsv) return;
    const link = document.createElement('a');
    link.href = `/api/exports/${state.savedCsv.id}`;
    link.download = state.savedCsv.name;
    document.body.appendChild(link); link.click(); link.remove();
    message('CSV downloaded.');
  });
  $('feature-select').addEventListener('change', renderFeatureChart);
  $('figure-view').addEventListener('click', () => {
    const active = document.body.classList.toggle('figure-mode');
    $('figure-view').setAttribute('aria-pressed', String(active));
    $('figure-view').textContent = active ? 'Exit figure view' : 'Figure view';
    requestAnimationFrame(() => {
      Object.values(state.charts).forEach(chart => chart.resize());
      renderCharts();
    });
  });
  for (const button of document.querySelectorAll('.chart-export')) {
    button.textContent = 'Save SVG';
    button.addEventListener('click', () => {
      const key = button.dataset.chart;
      const chart = state.charts[key];
      if (!chart) return;
      const link = document.createElement('a');
      link.href = chart.getDataURL({type: 'svg', backgroundColor: '#ffffff'});
      link.download = `cts_${state.matrix}_${chartNames[key]}.svg`;
      document.body.appendChild(link); link.click(); link.remove();
    });
  }
  window.addEventListener('resize', () => {
    Object.values(state.charts).forEach(chart => chart.resize());
    renderCharts();
  });
  $('history-refresh').addEventListener('click', loadExports);
  $('figure-view').disabled = true;
  updateSelection();
  loadExports();
})();
