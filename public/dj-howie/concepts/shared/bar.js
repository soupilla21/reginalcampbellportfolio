/* Opened in its own tab from the survey: close it. If the browser refuses, go to the survey. */
document.querySelector('.preview-bar a').addEventListener('click', (e) => {
  e.preventDefault();
  window.close();
  setTimeout(() => { location.href = '/dj-howie'; }, 250);
});
