(function(){const d=typeof window>"u"?require("../assets/js/site-icons"):window.SiteIcons;function i(e){return String(e||"").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;")}function y(e,t){return typeof e.selected=="boolean"?e.selected:t<3}function h(e){const t=i(e.alt||e.title),o=e.geometryImage||e.image||e.poster,r=o?`<img class="portfolio-project-cover-image portfolio-project-cover-image--base" src="${i(o)}" alt="${t}" loading="lazy" decoding="async">`:"";return e.video?`${r}
                <video data-src="${i(e.video)}" preload="none" loop muted playsinline aria-hidden="true"></video>`:e.geometryImage&&e.image?`${r}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--texture" data-src="${i(e.image)}" alt="" aria-hidden="true" decoding="async">`:e.hoverImage?`${r}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--hover" data-src="${i(e.hoverImage)}" alt="" aria-hidden="true" decoding="async">`:r}function b(e){return(e.tags||[]).slice(0,2).map(t=>`<span class="portfolio-project-tag">${i(t)}</span>`).join("")}function w(e){const t=e.featureDetails;if(!t||typeof t!="object")return"";const o=[["Capabilities",t.capabilities],["Contribution",t.contribution]].filter(([,r])=>typeof r=="string"&&r.trim());return o.length?`
            <dl class="portfolio-project-feature-details">
                ${o.map(([r,l])=>`
                    <div class="portfolio-project-feature-detail">
                        <dt>${i(r)}</dt>
                        <dd>${i(l)}</dd>
                    </div>
                `).join("")}
            </dl>
        `:""}function p(e,t=0){const o=y(e,t),r=e.featured===!0,l=Number.isFinite(Number(e.allOrder))?Number(e.allOrder):t,s=e.external?' target="_blank" rel="noopener noreferrer"':"",c=e.external?` ${d.render("box-arrow-up-right")}`:"",a=e.typeLabel?`<span class="portfolio-project-eyebrow">${i(e.typeLabel)}</span>`:"",n=b(e),H=r?w(e):"",S=e.accolade?`<span class="portfolio-project-accolade">${i(e.accolade)}</span>`:"",k=o?"":" hidden",E=`
            <a class="portfolio-project-cover-link" href="${i(e.url)}"${s} aria-label="View ${i(e.title)}">
                <span class="portfolio-project-cover">
                    ${h(e)}
                </span>
            </a>
        `,I=`
            ${a}
            <a class="portfolio-project-title-link" href="${i(e.url)}"${s}>
                <span class="portfolio-project-title">${i(e.title)}${c}</span>
            </a>
        `,q=`
            <span class="portfolio-project-summary">${i(e.summary)}</span>
            ${H}
            <span class="portfolio-project-tags">${n}</span>
            <span class="portfolio-project-meta">
                <span>${i(e.organization)} / ${i(e.period)}</span>
                ${S}
            </span>
        `,L=`
            <div class="portfolio-project-layout">
                ${E}
                <div class="portfolio-project-body">
                    ${I}
                    ${q}
                </div>
            </div>
        `;return`
            <article class="portfolio-project-item${r?" portfolio-project-item--featured":""}" data-project-id="${i(e.id)}" data-selected="${o?"true":"false"}" data-selected-order="${t}" data-all-order="${l}"${k}>
                ${L}
            </article>
        `}function f(e){const t=e.icon||"link",r=/^https?:\/\//.test(e.url||"")?' target="_blank" rel="noopener noreferrer"':"";return`
            <a class="portfolio-paper-link" href="${i(e.url)}"${r}>
                ${d.render(t)}
                ${i(e.label)}
            </a>
        `}function u(e){const t=(e.links||[]).length?e.links.map(f).join(""):"";return`
            <li class="portfolio-publication">
                <div class="portfolio-publication-copy">
                    <h3>${i(e.title)}</h3>
                    <p class="portfolio-publication-authors">${e.authorsHtml}</p>
                    <p class="portfolio-publication-venue">${e.venueHtml}</p>
                </div>
                ${t?`<div class="portfolio-paper-links">${t}</div>`:""}
            </li>
        `}function m(e){const t=e.titleHtml||i(e.title),o=(e.links||[]).length?e.links.map(f).join(""):"";return`
            <li class="portfolio-talk">
                <time>${i(e.date)}</time>
                <div>
                    <h3>${t}</h3>
                    <p>${e.venueHtml}</p>
                </div>
                ${o?`<div class="portfolio-paper-links portfolio-talk-links">${o}</div>`:""}
            </li>
        `}function g(e,t){const o=t==="all"?"all":"selected";e.dispatchEvent(new Event("portfolio:filter-change",{bubbles:!0})),e.dataset.portfolioView=o;try{sessionStorage.setItem("portfolio-project-view",o)}catch{}const r=e.querySelector(".portfolio-project-list"),l=o==="all"?"allOrder":"selectedOrder",s=Array.from(e.querySelectorAll(".portfolio-project-item")).sort((a,n)=>Number(a.dataset[l])-Number(n.dataset[l]));s.forEach(a=>r?.appendChild(a));const c=[];s.forEach(a=>{a.hidden=o==="selected"&&a.dataset.selected!=="true",a.classList.remove("is-last-visible"),a.hidden||c.push(a)}),c[c.length-1]?.classList.add("is-last-visible"),e.querySelectorAll("[data-portfolio-view]").forEach(a=>{const n=a.dataset.portfolioView===o;a.classList.toggle("filter-active",n),a.setAttribute("aria-pressed",n?"true":"false")})}function $(e){if(!e||e.dataset.filtersBound==="true")return;e.dataset.filtersBound="true";const t=Array.from(e.querySelectorAll(".portfolio-project-item")),o={selected:t.filter(l=>l.dataset.selected==="true").length,all:t.length};e.querySelectorAll("[data-portfolio-count]").forEach(l=>{l.textContent=o[l.dataset.portfolioCount]??""}),e.querySelectorAll("[data-portfolio-view]").forEach(l=>{const s=()=>g(e,l.dataset.portfolioView);l.addEventListener("click",s)});let r=e.dataset.portfolioView||"selected";try{r=sessionStorage.getItem("portfolio-project-view")||r}catch{}g(e,r)}const j={renderProject:p,renderPublication:u,renderTalk:m};if(typeof module=="object"&&module.exports&&(module.exports=j),typeof document>"u")return;async function v(){const e=document.getElementById("portfolio"),t=document.getElementById("portfolio-projects"),o=document.getElementById("portfolio-publications"),r=document.getElementById("portfolio-talks"),l=()=>{e&&(e.dataset.sectionReady="true",e.dispatchEvent(new CustomEvent("portfolio:section-ready")))};if(t?.querySelector(".portfolio-project-item")&&o?.querySelector(".portfolio-publication")&&r?.querySelector(".portfolio-talk")){$(e),l();return}if(!t||!o||!r||!window.siteDataClient){l();return}try{const s=await window.siteDataClient.loadSiteData();t.className="portfolio-project-list",t.querySelector(".portfolio-project-item")||(t.innerHTML=(s.portfolioProjects||[]).map(p).join("")),o.querySelector(".portfolio-publication")||(o.innerHTML=(s.publications||[]).map(u).join("")),r.querySelector(".portfolio-talk")||(r.innerHTML=(s.talks||[]).map(m).join("")),window.initPortfolioBoxes&&window.initPortfolioBoxes(t),$(e)}catch(s){console.error(s)}finally{l()}}document.readyState==="loading"?document.addEventListener("DOMContentLoaded",v,{once:!0}):v()})();
