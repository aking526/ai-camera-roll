'use strict';

(async () => {
  const get = id => document.getElementById(id);
  const [exhibit, error, tabs, frame, original, edited, diff, box, slider, showBox, showDiff] = [
    'compare', 'repair-error', 'repair-cases', 'repair-frame', 'repair-original',
    'repair-edited', 'repair-diff', 'repair-box', 'repair-slider', 'repair-show-box', 'repair-show-diff',
  ].map(get);
  const radio = [...document.querySelectorAll('input[name="edit"]')];
  const labels = {locked: 'Region-locked edit', full_frame: 'Full-frame edit'};
  let data;
  try {
    const response = await fetch('repair-study/evidence.json');
    if (!response.ok) throw new Error('Comparison file is unavailable.');
    data = await response.json();
    if (!data.cases.length) throw new Error('No cases were saved.');
  } catch {
    error.textContent = 'The saved comparisons could not be loaded. Reload the local demo to try again.';
    return;
  }

  const imageRoot = 'assets/images';
  const evidenceRoot = 'repair-study';
  const buttons = data.cases.map(item => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = item.label;
    button.addEventListener('click', () => {
      history.replaceState(null, '', '#' + item.id);
      select();
    });
    tabs.append(button);
    return button;
  });
  let current;
  let loaded;
  let revision = 0;

  function updateSlider() {
    frame.style.setProperty('--split', slider.value + '%');
    slider.setAttribute('aria-valuetext', slider.value + '% original');
  }

  function select() {
    current = data.cases.find(item => '#' + item.id === location.hash) ?? data.cases[0];
    buttons.forEach((button, index) => button.setAttribute('aria-pressed', data.cases[index] === current));
    get('repair-title').textContent = current.title;
    get('repair-detail').textContent = current.detail;
    get('repair-fingers').hidden = current.id !== 'january';
    const reference = get('repair-reference');
    reference.src = imageRoot + '/references/objects/' + current.reference;
    reference.alt = 'Canonical object reference for ' + current.title.toLowerCase();
    const [width, height] = current.size;
    const [left, top, right, bottom] = current.box;
    box.style.left = left / width * 100 + '%';
    box.style.top = top / height * 100 + '%';
    box.style.width = (right - left) / width * 100 + '%';
    box.style.height = (bottom - top) / height * 100 + '%';
    updateMode();
  }

  function updateMode() {
    const selected = radio.find(input => input.checked).value;
    const filename = selected === 'locked' ? 'locked.png' : 'full-frame.png';
    const count = current[selected];
    get('repair-count').textContent = count.outside_changed_by_at_least_24.toLocaleString();
    get('repair-stat-label').textContent = 'pixels outside the box changed by 24 or more levels in a color channel.';
    get('repair-stat-detail').textContent = 'Counting even a one-level change: ' + count.outside_changed.toLocaleString()
      + ' of ' + count.outside_pixels.toLocaleString() + ' outside pixels.';
    get('repair-right-label').textContent = labels[selected];
    get('repair-prompt').textContent = current[selected === 'locked' ? 'local_prompt' : 'full_frame_prompt'];
    get('repair-model').textContent = 'OpenRouter image model: ' + data.model;
    const url = evidenceRoot + '/' + current.id + '/' + filename;
    const download = get('repair-download');
    download.href = url;
    download.download = current.id + '-' + filename;
    original.alt = current.label + ', original';
    edited.alt = current.label + ', ' + labels[selected].toLowerCase();
    error.hidden = true;
    diff.hidden = true;
    original.src = imageRoot + '/photos/' + current.source;
    edited.src = url;
    const request = ++revision;
    loaded = Promise.all([original.decode(), edited.decode()]).then(() => true, () => {
      if (request === revision) {
        error.textContent = 'An image could not be loaded for this comparison.';
        error.hidden = false;
      }
      return false;
    });
    updateDifference();
  }

  async function updateDifference() {
    diff.hidden = true;
    if (!showDiff.checked) return;
    const request = revision;
    if (!await loaded || revision !== request || !showDiff.checked) return;
    const [width, height] = current.size;
    diff.width = width;
    diff.height = height;
    const canvas = diff.getContext('2d', {willReadFrequently: true});
    canvas.drawImage(original, 0, 0, width, height);
    const before = canvas.getImageData(0, 0, width, height).data;
    canvas.drawImage(edited, 0, 0, width, height);
    const after = canvas.getImageData(0, 0, width, height).data;
    const highlights = canvas.createImageData(width, height);
    for (let index = 0; index < before.length; index += 4) {
      const strength = Math.max(
        Math.abs(before[index] - after[index]),
        Math.abs(before[index + 1] - after[index + 1]),
        Math.abs(before[index + 2] - after[index + 2]),
      );
      if (strength >= 24) {
        highlights.data[index] = 255;
        highlights.data[index + 1] = 191;
        highlights.data[index + 2] = 45;
        highlights.data[index + 3] = Math.min(206, strength * 5);
      }
    }
    canvas.putImageData(highlights, 0, 0);
    diff.hidden = false;
  }

  function moveDivider(event) {
    const bounds = frame.getBoundingClientRect();
    slider.value = Math.max(0, Math.min(100, Math.round((event.clientX - bounds.left) / bounds.width * 100)));
    updateSlider();
  }

  frame.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    frame.setPointerCapture(event.pointerId);
    moveDivider(event);
  });
  frame.addEventListener('pointermove', event => {
    if (frame.hasPointerCapture(event.pointerId)) moveDivider(event);
  });
  slider.addEventListener('input', updateSlider);
  showBox.addEventListener('change', () => { box.hidden = !showBox.checked; });
  showDiff.addEventListener('change', updateDifference);
  radio.forEach(input => input.addEventListener('change', updateMode));
  window.addEventListener('hashchange', select);
  exhibit.hidden = false;
  updateSlider();
  select();
})();
