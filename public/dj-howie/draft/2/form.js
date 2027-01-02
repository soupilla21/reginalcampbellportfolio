/* Booking form: checks the fields, then says plainly that nothing was sent until data-endpoint is set. */
document.querySelectorAll('form[data-endpoint]').forEach((form) => {
  const help = form.querySelector('[aria-live]');
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const fields = [...form.querySelectorAll('input,select,textarea')];
    fields.forEach((f) => { f.removeAttribute('aria-describedby'); if (f.checkValidity()) f.removeAttribute('aria-invalid'); else f.setAttribute('aria-invalid', 'true'); });
    help.textContent = '';
    const bad = fields.find((f) => !f.checkValidity());
    if (bad) {
      const label = bad.labels[0].textContent.trim().toLowerCase();
      help.textContent = bad.type === 'email' && bad.value ? 'That email looks incomplete. Write it as name@example.com.' : 'Please fill in ' + label + '.';
      bad.setAttribute('aria-describedby', help.id); bad.focus(); return;
    }
    if (!form.dataset.endpoint) { help.textContent = 'Nothing was sent. This is a preview, and the form is not connected yet.'; return; }
    const send = form.querySelector('[type=submit]');
    if (send.disabled) return;
    send.disabled = true;
    fetch(form.dataset.endpoint, { method: 'POST', body: new FormData(form) })
      .then((r) => { help.textContent = r.ok ? 'Thanks. Howie has your request.' : 'That did not go through. Try again in a minute.'; })
      .catch(() => { help.textContent = 'That did not go through. Try again in a minute.'; })
      .finally(() => { send.disabled = false; });
  });
});
