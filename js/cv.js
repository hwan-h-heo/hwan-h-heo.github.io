/* The shared portfolio script owns the theme, including history restores. */
(() => {
  document.getElementById('theme').hidden = false;
  const toc = [...document.querySelectorAll('.rail nav a')];
  const sections = toc.map(a => document.querySelector(a.hash));
  let scheduled = false;
  function update() {
    scheduled = false;
    let at = 0;
    for (let i=0;i<sections.length;i++) {
      if(sections[i].getBoundingClientRect().top < innerHeight * .33) at=i;
    }
    if (scrollY+innerHeight >= document.documentElement.scrollHeight-1) {
      const chosen = toc.findIndex(a => a.hash === location.hash);
      at = chosen >= 0 && sections[chosen].getBoundingClientRect().top >= 78 ? chosen : toc.length-1;
    }
    toc.forEach((a,i) => i===at ? a.setAttribute('aria-current','location') : a.removeAttribute('aria-current'));
  }
  function next() { if(!scheduled){ scheduled=true; requestAnimationFrame(update); } }
  addEventListener('scroll',next,{passive:true});
  addEventListener('resize',next);
  addEventListener('hashchange',next);
  document.fonts.ready.then(update);
  update();
})();
