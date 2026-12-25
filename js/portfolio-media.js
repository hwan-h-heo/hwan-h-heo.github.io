function initPortfolioBoxes(root = document) {
  const pointer = matchMedia('(hover: hover) and (pointer: fine)');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');

  root.querySelectorAll('.portfolio-project-cover-link:not([data-portfolio-bound])').forEach(box => {
    const video = box.querySelector('video[data-src]');
    const reverse = box.querySelector('img[data-src]');
    if (!video && !reverse) return;
    box.dataset.portfolioBound = 'true';

    let timer;
    let active = false;
    function stop() {
      clearTimeout(timer);
      active = false;
      if (!video?.hasAttribute('src')) return;
      video.classList.remove('is-playing');
      video.pause();
      if (video.readyState) video.currentTime = 0;
    }

    function activate() {
      if (document.hidden || navigator.connection?.saveData) return;
      if (reverse) {
        if (!reverse.hasAttribute('src')) reverse.src = reverse.dataset.src;
        return;
      }
      if (reduced.matches || active) return;
      active = true;
      // A pointer passing across the list should never start a video transfer.
      timer = setTimeout(() => {
        if (!video.hasAttribute('src')) video.src = video.dataset.src;
        video.play().catch(() => video.classList.remove('is-playing'));
      }, 220);
    }

    reverse?.addEventListener('load', () => reverse.classList.add('is-ready'));
    video?.addEventListener('playing', () => {
      if (active) video.classList.add('is-playing');
      else stop();
    });
    video?.addEventListener('error', () => {
      stop();
      video.removeAttribute('src');
    });
    box.addEventListener('mouseenter', () => { if (pointer.matches) activate(); });
    box.addEventListener('mouseleave', stop);
    box.addEventListener('focus', () => { if (box.matches(':focus-visible')) activate(); });
    box.addEventListener('blur', stop);
    document.addEventListener('portfolio:chapter-change', stop);
    document.addEventListener('portfolio:filter-change', stop);
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    reduced.addEventListener('change', stop);
    navigator.connection?.addEventListener?.('change', () => { if (navigator.connection.saveData) stop(); });
  });
}

window.initPortfolioBoxes = initPortfolioBoxes;
document.addEventListener('DOMContentLoaded', () => initPortfolioBoxes());
