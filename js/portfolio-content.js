(function() {
    const icons = typeof window === 'undefined'
        ? require('../assets/js/site-icons')
        : window.SiteIcons;
    function escapeHtml(value) {
        return String(value || '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function isSelectedProject(project, index) {
        if (typeof project.selected === 'boolean') {
            return project.selected;
        }
        return index < 3;
    }

    function renderMedia(project) {
        const alt = escapeHtml(project.alt || project.title);
        const image = project.geometryImage || project.image || project.poster;
        const still = image
            ? `<img class="portfolio-project-cover-image portfolio-project-cover-image--base" src="${escapeHtml(image)}" alt="${alt}" loading="lazy" decoding="async">`
            : '';
        if (project.video) {
            return `${still}
                <video data-src="${escapeHtml(project.video)}" preload="none" loop muted playsinline aria-hidden="true"></video>`;
        }
        if (project.geometryImage && project.image) {
            return `${still}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--texture" data-src="${escapeHtml(project.image)}" alt="" aria-hidden="true" decoding="async">`;
        }
        if (project.hoverImage) {
            return `${still}
                <img class="portfolio-project-cover-image portfolio-project-cover-image--hover" data-src="${escapeHtml(project.hoverImage)}" alt="" aria-hidden="true" decoding="async">`;
        }
        return still;
    }

    function renderProjectTags(project) {
        return (project.tags || [])
            .slice(0, 2)
            .map((tag) => `<span class="portfolio-project-tag">${escapeHtml(tag)}</span>`)
            .join('');
    }

    function renderProjectFeatureDetails(project) {
        const featureDetails = project.featureDetails;
        if (!featureDetails || typeof featureDetails !== 'object') {
            return '';
        }

        const details = [
            ['Capabilities', featureDetails.capabilities],
            ['Contribution', featureDetails.contribution]
        ].filter(([, value]) => typeof value === 'string' && value.trim());

        if (!details.length) {
            return '';
        }

        return `
            <dl class="portfolio-project-feature-details">
                ${details.map(([label, value]) => `
                    <div class="portfolio-project-feature-detail">
                        <dt>${escapeHtml(label)}</dt>
                        <dd>${escapeHtml(value)}</dd>
                    </div>
                `).join('')}
            </dl>
        `;
    }

    function renderProject(project, index = 0) {
        const selected = isSelectedProject(project, index);
        const featured = project.featured === true;
        const allOrder = Number.isFinite(Number(project.allOrder)) ? Number(project.allOrder) : index;
        const targetAttrs = project.external ? ' target="_blank" rel="noopener noreferrer"' : '';
        const externalIcon = project.external ? ` ${icons.render('box-arrow-up-right')}` : '';
        const eyebrowHtml = project.typeLabel
            ? `<span class="portfolio-project-eyebrow">${escapeHtml(project.typeLabel)}</span>`
            : '';
        const tagsHtml = renderProjectTags(project);
        const featureDetailsHtml = featured ? renderProjectFeatureDetails(project) : '';
        const accoladeHtml = project.accolade
            ? `<span class="portfolio-project-accolade">${escapeHtml(project.accolade)}</span>`
            : '';
        const hidden = selected ? '' : ' hidden';
        const coverHtml = `
            <a class="portfolio-project-cover-link" href="${escapeHtml(project.url)}"${targetAttrs} aria-label="View ${escapeHtml(project.title)}">
                <span class="portfolio-project-cover">
                    ${renderMedia(project)}
                </span>
            </a>
        `;
        const headerHtml = `
            ${eyebrowHtml}
            <a class="portfolio-project-title-link" href="${escapeHtml(project.url)}"${targetAttrs}>
                <span class="portfolio-project-title">${escapeHtml(project.title)}${externalIcon}</span>
            </a>
        `;
        const detailsHtml = `
            <span class="portfolio-project-summary">${escapeHtml(project.summary)}</span>
            ${featureDetailsHtml}
            <span class="portfolio-project-tags">${tagsHtml}</span>
            <span class="portfolio-project-meta">
                <span>${escapeHtml(project.organization)} / ${escapeHtml(project.period)}</span>
                ${accoladeHtml}
            </span>
        `;
        const layoutHtml = `
            <div class="portfolio-project-layout">
                ${coverHtml}
                <div class="portfolio-project-body">
                    ${headerHtml}
                    ${detailsHtml}
                </div>
            </div>
        `;

        return `
            <article class="portfolio-project-item${featured ? ' portfolio-project-item--featured' : ''}" data-project-id="${escapeHtml(project.id)}" data-selected="${selected ? 'true' : 'false'}" data-selected-order="${index}" data-all-order="${allOrder}"${hidden}>
                ${layoutHtml}
            </article>
        `;
    }

    function renderLink(link) {
        const icon = link.icon || 'link';
        const external = /^https?:\/\//.test(link.url || '');
        const targetAttrs = external ? ' target="_blank" rel="noopener noreferrer"' : '';
        return `
            <a class="portfolio-paper-link" href="${escapeHtml(link.url)}"${targetAttrs}>
                ${icons.render(icon)}
                ${escapeHtml(link.label)}
            </a>
        `;
    }

    function renderPublication(publication) {
        const linksHtml = (publication.links || []).length
            ? publication.links.map(renderLink).join('')
            : '';

        return `
            <li class="portfolio-publication">
                <div class="portfolio-publication-copy">
                    <h3>${escapeHtml(publication.title)}</h3>
                    <p class="portfolio-publication-authors">${publication.authorsHtml}</p>
                    <p class="portfolio-publication-venue">${publication.venueHtml}</p>
                </div>
                ${linksHtml ? `<div class="portfolio-paper-links">${linksHtml}</div>` : ''}
            </li>
        `;
    }

    function talkCount(talks) {
        return talks.length + (talks.length === 1 ? ' talk' : ' talks');
    }

    function renderTalk(talk) {
        const titleHtml = talk.titleHtml || escapeHtml(talk.title);
        const linksHtml = (talk.links || []).length
            ? talk.links.map(renderLink).join('')
            : '';

        return `
            <li class="portfolio-talk">
                <time>${escapeHtml(talk.date)}</time>
                <div>
                    <h3>${titleHtml}</h3>
                    <p>${talk.venueHtml}</p>
                </div>
                ${linksHtml ? `<div class="portfolio-paper-links portfolio-talk-links">${linksHtml}</div>` : ''}
            </li>
        `;
    }

    function setPortfolioView(section, view) {
        const resolvedView = view === 'all' ? 'all' : 'selected';
        section.dispatchEvent(new Event('portfolio:filter-change', { bubbles: true }));
        section.dataset.portfolioView = resolvedView;
        try { sessionStorage.setItem('portfolio-project-view', resolvedView); } catch {}

        const projectList = section.querySelector('.portfolio-project-list');
        const orderKey = resolvedView === 'all' ? 'allOrder' : 'selectedOrder';
        const projectItems = Array.from(section.querySelectorAll('.portfolio-project-item'))
            .sort((first, second) => Number(first.dataset[orderKey]) - Number(second.dataset[orderKey]));
        projectItems.forEach((item) => projectList?.appendChild(item));

        const visibleItems = [];
        projectItems.forEach((item) => {
            item.hidden = resolvedView === 'selected' && item.dataset.selected !== 'true';
            item.classList.remove('is-last-visible');
            if (!item.hidden) {
                visibleItems.push(item);
            }
        });
        visibleItems[visibleItems.length - 1]?.classList.add('is-last-visible');

        section.querySelectorAll('[data-portfolio-view]').forEach((control) => {
            const active = control.dataset.portfolioView === resolvedView;
            control.classList.toggle('filter-active', active);
            control.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
    }

    function initPortfolioViewToggle(section) {
        if (!section || section.dataset.filtersBound === 'true') return;
        section.dataset.filtersBound = 'true';

        const projectItems = Array.from(section.querySelectorAll('.portfolio-project-item'));
        const counts = {
            selected: projectItems.filter((item) => item.dataset.selected === 'true').length,
            all: projectItems.length
        };

        section.querySelectorAll('[data-portfolio-count]').forEach((count) => {
            count.textContent = counts[count.dataset.portfolioCount] ?? '';
        });

        section.querySelectorAll('[data-portfolio-view]').forEach((control) => {
            const activate = () => setPortfolioView(section, control.dataset.portfolioView);
            control.addEventListener('click', activate);
        });

        let view = section.dataset.portfolioView || 'selected';
        try { view = sessionStorage.getItem('portfolio-project-view') || view; } catch {}
        setPortfolioView(section, view);
    }

    const api = {
        renderProject,
        renderPublication,
        talkCount,
        renderTalk
    };

    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    }

    if (typeof document === 'undefined') {
        return;
    }

    async function mountPortfolio() {
        const section = document.getElementById('portfolio');
        const projectContainer = document.getElementById('portfolio-projects');
        const publicationsContainer = document.getElementById('portfolio-publications');
        const talksContainer = document.getElementById('portfolio-talks');
        const markReady = () => {
            if (!section) return;
            section.dataset.sectionReady = 'true';
            section.dispatchEvent(new CustomEvent('portfolio:section-ready'));
        };

        // The static build already rendered all three lists.
        if (projectContainer?.querySelector('.portfolio-project-item') &&
            publicationsContainer?.querySelector('.portfolio-publication') && talksContainer?.querySelector('.portfolio-talk')) {
            initPortfolioViewToggle(section);
            markReady();
            return;
        }
        if (!projectContainer || !publicationsContainer || !talksContainer || !window.siteDataClient) {
            markReady();
            return;
        }

        try {
            const siteData = await window.siteDataClient.loadSiteData();

            projectContainer.className = 'portfolio-project-list';

            if (!projectContainer.querySelector('.portfolio-project-item')) {
                projectContainer.innerHTML = (siteData.portfolioProjects || []).map(renderProject).join('');
            }
            if (!publicationsContainer.querySelector('.portfolio-publication')) {
                publicationsContainer.innerHTML = (siteData.publications || []).map(renderPublication).join('');
            }
            document.querySelectorAll('[data-talk-count]').forEach(node => {
                node.textContent = talkCount(siteData.talks || []);
            });
            if (!talksContainer.querySelector('.portfolio-talk')) {
                talksContainer.innerHTML = (siteData.talks || []).map(renderTalk).join('');
            }

            if (window.initPortfolioBoxes) {
                window.initPortfolioBoxes(projectContainer);
            }

            initPortfolioViewToggle(section);
        } catch (error) {
            console.error(error);
        } finally {
            markReady();
        }
    }

    // On deferred builds restore All and its sort order before the chapter
    // controller measures the list and restores the saved scroll position.
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountPortfolio, { once:true });
    else mountPortfolio();
})();
