(function() {
    const button = document.getElementById('lang-toggle-main');
    const intro = document.querySelector('[data-archive-kor]');
    const englishIntro = intro?.textContent;
    if (!button) {
        return;
    }

    function currentLanguage() {
        try {
            return localStorage.getItem('language') === 'kor' ? 'kor' : 'eng';
        } catch (error) {
            return 'eng';
        }
    }

    function setLanguage(language) {
        const targetLabel = language === 'eng' ? '한국어로 전환' : 'Switch to English';
        document.documentElement.lang = language === 'kor' ? 'ko' : 'en';
        button.textContent = language === 'eng' ? '가' : 'A';
        button.setAttribute('aria-label', targetLabel);
        button.setAttribute('title', targetLabel);
        if (intro) {
            intro.lang = language === 'kor' ? 'ko' : 'en';
            intro.textContent = language === 'kor' ? intro.dataset.archiveKor : englishIntro;
        }
        updateArchiveCards(language);
    }

    function formatArchiveDate(value, language) {
        return new Date(value + 'T00:00:00').toLocaleDateString(
            language === 'kor' ? 'ko-KR' : 'en-US',
            {
                year: 'numeric',
                month: 'long',
                day: 'numeric'
            }
        );
    }

    async function updateArchiveCards(language) {
        if (!window.siteDataClient) {
            return;
        }

        try {
            const siteData = await window.siteDataClient.loadSiteData();
            document.querySelectorAll('.post-preview[data-post-id]').forEach(function(card) {
                const post = siteData.postById[card.dataset.postId];
                if (!post) {
                    return;
                }

                const title = window.siteDataClient.getPostTitle(post, language);
                const subtitleText = window.siteDataClient.getPostSubtitle(post, language);
                const url = window.siteDataClient.getPostUrl(post, language);
                const titleLink = card.querySelector('.post-title a');
                const coverLink = card.querySelector('.post-card-cover');
                const coverImage = card.querySelector('img[data-blog-cover]');
                const subtitle = card.querySelector('.post-subtitle');
                const series = card.querySelector('[data-post-series]');
                const time = card.querySelector('.post-meta time');
                const textLanguage = window.siteDataClient.getPostLanguage(post, language) === 'kor' ? 'ko' : 'en';

                if (titleLink) {
                    titleLink.textContent = title;
                    titleLink.href = url;
                    titleLink.closest('.post-title')?.setAttribute('lang', textLanguage);
                }

                if (coverLink) {
                    coverLink.href = url;
                    coverLink.setAttribute('aria-label', 'Read ' + title);
                }

                if (coverImage) {
                    coverImage.alt = title + ' cover image';
                }

                if (subtitle) {
                    subtitle.textContent = subtitleText;
                    subtitle.setAttribute('lang', textLanguage);
                }

                if (series) {
                    series.textContent = siteData.series[post.series]?.[language]
                        || siteData.series[post.series]?.eng
                        || 'Series';
                }

                if (time) {
                    time.textContent = formatArchiveDate(post.date, language);
                }

                const languageNotice = card.querySelector('[data-post-language-note]');
                if (languageNotice) {
                    languageNotice.textContent = window.siteDataClient.getPostLanguageNotice(post, language);
                    languageNotice.hidden = !languageNotice.textContent;
                }

            });
        } catch (error) {
            console.warn('Failed to update archive language:', error);
        }
    }

    setLanguage(currentLanguage());
    button.addEventListener('click', function() {
        const nextLanguage = currentLanguage() === 'eng' ? 'kor' : 'eng';
        try {
            localStorage.setItem('language', nextLanguage);
        } catch (error) {}
        setLanguage(nextLanguage);
    });
})();
