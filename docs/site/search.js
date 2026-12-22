const field = document.querySelector('input[type=search]');
const results = document.querySelector('#results');
field.addEventListener('input', () => {
  results.replaceChildren();
  const query = field.value.trim().toLowerCase();
  if (!query) return;
  const hits = pages.filter(([label]) => label.toLowerCase().includes(query));
  for (const [label, url] of hits.slice(0, 12)) {
    const item = document.createElement('a');
    item.textContent = label;
    item.href = url;
    results.append(item);
  }
  if (!hits.length) results.textContent = 'No matching headings';
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && results.childNodes.length) {
    field.value = '';
    results.replaceChildren();
    field.focus();
  }
});
