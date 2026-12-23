const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

slider('epochs', 'Training steps', 150, 0, 600, 10)
slider('mix', 'Older cluster (%)', 35, 5, 95)
slider('seed', 'Random seed', 19, 1, 99)
function render() {
  let random = rng(num('seed')),
    normal = () =>
      Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(6.283185 * random())
  let data = Array.from(
      { length: 500 },
      () => normal() * 0.32 + (random() < num('mix') / 100 ? 0.9 : -0.85),
    ),
    mu = -1.1,
    s = 0.28,
    w = [0, 0, 0]
  const D = (x) => 1 / (1 + Math.exp(-w[0] - w[1] * x - w[2] * x * x))
  for (let e = 0; e < num('epochs'); e++) {
    let g = [0, 0, 0],
      a = 0,
      b = 0
    for (let i = 0; i < 64; i++) {
      let z = normal(),
        x = mu + s * z,
        y = data[Math.floor(random() * 500)],
        p = D(x),
        q = 1 - D(y)
      g[0] += q - p
      g[1] += q * y - p * x
      g[2] += q * y * y - p * x * x
      let grad = (1 - p) * (w[1] + 2 * x * w[2])
      a += grad
      b += grad * z
    }
    w = w.map((v, i) => 0.98 * v + (0.12 * g[i]) / 64)
    mu += (0.05 * a) / 64
    s = Math.max(0.1, s + (0.05 * b) / 64)
  }
  const hist = (x) => {
    let bins = Array(12).fill(0)
    x.forEach((v) => bins[Math.min(11, Math.max(0, Math.floor(6 + 3 * v)))]++)
    return bins
  }
  const real = hist(data),
    fake = hist(data.map(() => mu + s * normal()))
  out.innerHTML =
    hero(
      'Total variation · lower is closer',
      (sum(real.map((x, i) => Math.abs(x - fake[i]))) / 1000).toFixed(3),
    ) +
    graph([real, fake]) +
    '<small>Age bins · five-year steps centered around 50 · outer bins include tails<br>Mint reference / orange generated</small><p>A single bell-shaped generator can miss two peaks even when the mean matches.</p>'
  const diffs = real.map((n, i) => Math.abs(n - fake[i])),
    worst = diffs.indexOf(Math.max(...diffs))
  out.innerHTML +=
    '<p>Largest count gap · bin ' +
    (worst + 1) +
    ' of 12 · ' +
    real[worst] +
    ' reference / ' +
    fake[worst] +
    ' generated</p>' +
    real
      .map((n, i) =>
        bar(
          'Bin ' + (i + 1),
          fake[i],
          Math.max(...real, ...fake),
          fake[i] + ' vs ' + n,
        ),
      )
      .join('')
}

render()
