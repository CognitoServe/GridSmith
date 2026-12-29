/* Single-config Dataset link slot driven by docs/data/branding.json ("dataset_url").
 * While dataset_url is empty (""), nothing is injected or shown anywhere.
 */
(async () => {
  try {
    const res = await fetch('./data/branding.json', { cache: 'no-store' });
    if (!res.ok) return;
    const b = await res.json();
    const url = typeof b.dataset_url === 'string' ? b.dataset_url.trim() : '';
    if (!url || !/^https?:\/\//i.test(url)) return;

    const addLink = (sel, cls) => {
      const box = document.querySelector(sel);
      if (!box || box.querySelector('[data-dataset-slot]')) return;
      const a = document.createElement('a');
      a.href = url;
      a.textContent = 'Dataset';
      a.rel = 'noopener noreferrer';
      a.setAttribute('data-dataset-slot', '1');
      if (cls) a.className = cls;
      box.appendChild(a);
    };

    addLink('.nav-links', '');
    addLink('.mobile-menu', '');
    addLink('.footer-links', '');
    addLink('.hdr-right', 'btn-ui');

    const nbUrl = typeof b.notebook_url === 'string' ? b.notebook_url.trim() : '';
    const sec = document.getElementById('dataset-section');
    const cta = document.getElementById('dataset-link');
    if (sec && cta) {
      cta.href = url;
      if (nbUrl && /^https?:\/\//i.test(nbUrl) && !sec.querySelector('[data-notebook-slot]')) {
        const nb = document.createElement('a');
        nb.href = nbUrl;
        nb.textContent = 'View notebook';
        nb.rel = 'noopener noreferrer';
        nb.className = 'btn btn-secondary';
        nb.style.marginLeft = '12px';
        nb.setAttribute('data-notebook-slot', '1');
        cta.parentElement.appendChild(nb);
      }
      sec.hidden = false;
      sec.style.display = '';
    }
  } catch {
    /* Stay silent while unconfigured or offline */
  }
})();
