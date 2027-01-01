(function(){const d=typeof window>"u"?require("../assets/js/site-icons"):window.SiteIcons;function l(e){return String(e||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function h(e,t){return typeof e.selected=="boolean"?e.selected:t<3}function b(e){const t=l(e.alt||e.title),o=e.geometryImage||e.image||e.poster,r=o?`<img class="portfolio-project-cover-image portfolio-project-cover-image--base" src="${l(o)}" alt="${t}" loading="lazy" decoding="async">`:"";return e.video?`${r}
                <video data-src="${l(e.video)}" preload="none" loop muted playsinline aria-hidden="true"></video>`:e.geometryImage&&e.image?`${r}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--texture" data-src="${l(e.image)}" alt="" aria-hidden="true" decoding="async">`:e.hoverImage?`${r}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--hover" data-src="${l(e.hoverImage)}" alt="" aria-hidden="true" decoding="async">`:r}function w(e){return(e.tags||[]).slice(0,2).map(t=>`<span class="portfolio-project-tag">${l(t)}</span>`).join("")}function k(e){const t=e.featureDetails;if(!t||typeof t!="object")return"";const o=[["Capabilities",t.capabilities],["Contribution",t.contribution]].filter(([,r])=>typeof r=="string"&&r.trim());return o.length?`
            <dl class="portfolio-project-feature-details">
                ${o.map(([r,i])=>`
                    <div class="portfolio-project-feature-detail">
                        <dt>${l(r)}</dt>
                        <dd>${l(i)}</dd>
                    </div>
                `).join("")}
            </dl>
        `:""}function p(e,t=0){const o=h(e,t),r=e.featured===!0,i=Number.isFinite(Number(e.allOrder))?Number(e.allOrder):t,n=e.external?' target="_blank" rel="noopener noreferrer"':"",s=e.external?` ${d.render("box-arrow-up-right")}`:"",a=e.typeLabel?`<span class="portfolio-project-eyebrow">${l(e.typeLabel)}</span>`:"",c=w(e),j=r?k(e):"",H=e.accolade?`<span class="portfolio-project-accolade">${l(e.accolade)}</span>`:"",E=o?"":" hidden",q=`
            <a class="portfolio-project-cover-link" href="${l(e.url)}"${n} aria-label="View ${l(e.title)}">
                <span class="portfolio-project-cover">
                    ${b(e)}
                </span>
            </a>
        `,I=`
            ${a}
            <a class="portfolio-project-title-link" href="${l(e.url)}"${n}>
                <span class="portfolio-project-title">${l(e.title)}${s}</span>
            </a>
        `,C=`
            <span class="portfolio-project-summary">${l(e.summary)}</span>
            ${j}
            <span class="portfolio-project-tags">${c}</span>
            <span class="portfolio-project-meta">
                <span>${l(e.organization)} / ${l(e.period)}</span>
                ${H}
            </span>
        `,L=`
            <div class="portfolio-project-layout">
                ${q}
                <div class="portfolio-project-body">
                    ${I}
                    ${C}
                </div>
            </div>
        `;return`
            <article class="portfolio-project-item${r?" portfolio-project-item--featured":""}" data-project-id="${l(e.id)}" data-selected="${o?"true":"false"}" data-selected-order="${t}" data-all-order="${i}"${E}>
                ${L}
            </article>
        `}function f(e){const t=e.icon||"link",r=/^https?:\/\//.test(e.url||"")?' target="_blank" rel="noopener noreferrer"':"";return`
            <a class="portfolio-paper-link" href="${l(e.url)}"${r}>
                ${d.render(t)}
                ${l(e.label)}
            </a>
        `}function u(e){const t=(e.links||[]).length?e.links.map(f).join(""):"";return`
            <li class="portfolio-publication">
                <div class="portfolio-publication-copy">
                    <h3>${l(e.title)}</h3>
                    <p class="portfolio-publication-authors">${e.authorsHtml}</p>
                    <p class="portfolio-publication-venue">${e.venueHtml}</p>
                </div>
                ${t?`<div class="portfolio-paper-links">${t}</div>`:""}
            </li>
        `}function m(e){return e.length+(e.length===1?" talk":" talks")}function g(e){const t=e.titleHtml||l(e.title),o=(e.links||[]).length?e.links.map(f).join(""):"";return`
            <li class="portfolio-talk">
                <time>${l(e.date)}</time>
                <div>
                    <h3>${t}</h3>
                    <p>${e.venueHtml}</p>
                </div>
                ${o?`<div class="portfolio-paper-links portfolio-talk-links">${o}</div>`:""}
            </li>
        `}function $(e,t){const o=t==="all"?"all":"selected";e.dispatchEvent(new Event("portfolio:filter-change",{bubbles:!0})),e.dataset.portfolioView=o;try{sessionStorage.setItem("portfolio-project-view",o)}catch{}const r=e.querySelector(".portfolio-project-list"),i=o==="all"?"allOrder":"selectedOrder",n=Array.from(e.querySelectorAll(".portfolio-project-item")).sort((a,c)=>Number(a.dataset[i])-Number(c.dataset[i]));n.forEach(a=>r?.appendChild(a));const s=[];n.forEach(a=>{a.hidden=o==="selected"&&a.dataset.selected!=="true",a.classList.remove("is-last-visible"),a.hidden||s.push(a)}),s[s.length-1]?.classList.add("is-last-visible"),e.querySelectorAll("[data-portfolio-view]").forEach(a=>{const c=a.dataset.portfolioView===o;a.classList.toggle("filter-active",c),a.setAttribute("aria-pressed",c?"true":"false")})}function y(e){if(!e||e.dataset.filtersBound==="true")return;e.dataset.filtersBound="true";const t=Array.from(e.querySelectorAll(".portfolio-project-item")),o={selected:t.filter(i=>i.dataset.selected==="true").length,all:t.length};e.querySelectorAll("[data-portfolio-count]").forEach(i=>{i.textContent=o[i.dataset.portfolioCount]??""}),e.querySelectorAll("[data-portfolio-view]").forEach(i=>{const n=()=>$(e,i.dataset.portfolioView);i.addEventListener("click",n)});let r=e.dataset.portfolioView||"selected";try{r=sessionStorage.getItem("portfolio-project-view")||r}catch{}$(e,r)}const S={renderProject:p,renderPublication:u,talkCount:m,renderTalk:g};if(typeof module=="object"&&module.exports&&(module.exports=S),typeof document>"u")return;async function v(){const e=document.getElementById("portfolio"),t=document.getElementById("portfolio-projects"),o=document.getElementById("portfolio-publications"),r=document.getElementById("portfolio-talks"),i=()=>{e&&(e.dataset.sectionReady="true",e.dispatchEvent(new CustomEvent("portfolio:section-ready")))};if(t?.querySelector(".portfolio-project-item")&&o?.querySelector(".portfolio-publication")&&r?.querySelector(".portfolio-talk")){y(e),i();return}if(!t||!o||!r||!window.siteDataClient){i();return}try{const n=await window.siteDataClient.loadSiteData();t.className="portfolio-project-list",t.querySelector(".portfolio-project-item")||(t.innerHTML=(n.portfolioProjects||[]).map(p).join("")),o.querySelector(".portfolio-publication")||(o.innerHTML=(n.publications||[]).map(u).join("")),document.querySelectorAll("[data-talk-count]").forEach(s=>{s.textContent=m(n.talks||[])}),r.querySelector(".portfolio-talk")||(r.innerHTML=(n.talks||[]).map(g).join("")),window.initPortfolioBoxes&&window.initPortfolioBoxes(t),y(e)}catch(n){console.error(n)}finally{i()}}document.readyState==="loading"?document.addEventListener("DOMContentLoaded",v,{once:!0}):v()})();
