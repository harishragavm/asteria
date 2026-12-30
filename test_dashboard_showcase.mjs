import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import { createServer } from 'vite';

const ROOT_DIR = process.cwd();

test('Dashboard five anime companion showcase, distinct CSS intro animations, reduced-motion, and modal preselection', async () => {
  const vite = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });

  try {
    const React = (await import('react')).default;
    const { renderToStaticMarkup } = await import('react-dom/server');
    const { MemoryRouter } = await import('react-router-dom');

    const { AuthProvider } = await vite.ssrLoadModule('/src/context/AuthContext.jsx');
    const { default: CompanionShowcaseGrid, DEFAULT_SHOWCASE_TEMPLATES } = await vite.ssrLoadModule(
      '/src/components/studio/CompanionShowcaseGrid.jsx'
    );
    const { default: DashboardPage } = await vite.ssrLoadModule('/src/pages/DashboardPage.jsx');
    const { default: CharacterCreatorModal } = await vite.ssrLoadModule(
      '/src/components/studio/CharacterCreatorModal.jsx'
    );

    assert.equal(DEFAULT_SHOWCASE_TEMPLATES.length, 5);
    assert.equal(CompanionShowcaseGrid.$$typeof, Symbol.for('react.memo'));

    const showcaseHtml = renderToStaticMarkup(
      React.createElement(CompanionShowcaseGrid, {
        templates: DEFAULT_SHOWCASE_TEMPLATES,
        onSelectTemplate: () => {}
      })
    );

    for (const tpl of DEFAULT_SHOWCASE_TEMPLATES) {
      assert.match(showcaseHtml, new RegExp(`data-template-id="${tpl.template_id}"`));
      assert.match(showcaseHtml, new RegExp(`showcase-intro--${tpl.template_id}`));
      assert.match(showcaseHtml, new RegExp(`showcase-idle--${tpl.template_id}`));
      assert.match(showcaseHtml, new RegExp(`/companions/${tpl.template_id}\\.png`));
      assert.match(showcaseHtml, new RegExp(`Choose ${tpl.label}`));
    }

    const dashHtml = renderToStaticMarkup(
      React.createElement(
        AuthProvider,
        null,
        React.createElement(MemoryRouter, null, React.createElement(DashboardPage))
      )
    );
    assert.match(dashHtml, /Starter Companion Templates/);
    assert.match(dashHtml, /Meet ASTERIA&#x27;s Five Anime Friends|Meet ASTERIA's Five Anime Friends/);
    assert.match(dashHtml, /Male Friend/);
    assert.match(dashHtml, /Female Friend/);
    assert.match(dashHtml, /Kid Friend/);
    assert.match(dashHtml, /Dog Friend/);
    assert.match(dashHtml, /Cat Friend/);
    assert.match(dashHtml, /btn__spinner/);

    const modalHtml = renderToStaticMarkup(
      React.createElement(CharacterCreatorModal, {
        isOpen: true,
        initialTemplateId: 'cat_friend',
        onClose: () => {},
        onCharacterCreated: () => {}
      })
    );
    assert.match(modalHtml, /Choose your Friend/);

    const css = await fs.readFile(path.join(ROOT_DIR, 'src/styles/dashboard.css'), 'utf8');
    assert.match(css, /grid-template-columns:\s*repeat\(5,\s*minmax\(0,\s*1fr\)\)/);
    assert.match(css, /@keyframes showcase-intro-male/);
    assert.match(css, /@keyframes showcase-intro-female/);
    assert.match(css, /@keyframes showcase-intro-kid/);
    assert.match(css, /@keyframes showcase-intro-dog/);
    assert.match(css, /@keyframes showcase-intro-cat/);
    assert.match(css, /@media \(prefers-reduced-motion: reduce\)[\s\S]*showcase-intro--cat_friend/);
  } finally {
    await vite.close();
  }
});
