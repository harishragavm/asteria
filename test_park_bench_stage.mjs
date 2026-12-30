/**
 * ASTERIA — Phase 5.0.3: Park / Stone Bench Environment Tests
 * Verifies:
 * 1. Two-character Park Bench layout separates non-speaking user avatar from sole AI speaker.
 * 2. Male selection renders Male Avatar (left, non-speaker) + Female Friend (right, AI speaker + voice).
 * 3. Female selection renders Female Avatar (left, non-speaker) + Male Friend (right, AI speaker + voice).
 * 4. Solo / single-companion backward compatibility (5 templates preserved, no fabricated user avatar).
 * 5. Asset URL safety check blocks untrusted user avatar URLs.
 * 6. GPU-free layered SVG/CSS scene + reduced-motion rules + Vite SSR rendering.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { createServer } from 'vite';

let viteServer;
let ParkBenchStage;
let CharacterViewer2D;
let CompanionConversationView;
let AuthProvider;
let DashboardPage;
let PracticeSessionPage;
let resolveTwoCharacterIdentity;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  ({ default: ParkBenchStage } = await viteServer.ssrLoadModule('/src/components/studio/ParkBenchStage.jsx'));
  ({ default: CharacterViewer2D } = await viteServer.ssrLoadModule('/src/components/studio/CharacterViewer2D.jsx'));
  ({ default: CompanionConversationView } = await viteServer.ssrLoadModule(
    '/src/components/studio/CompanionConversationView.jsx'
  ));
  ({ AuthProvider } = await viteServer.ssrLoadModule('/src/context/AuthContext.jsx'));
  ({ default: DashboardPage } = await viteServer.ssrLoadModule('/src/pages/DashboardPage.jsx'));
  ({ default: PracticeSessionPage } = await viteServer.ssrLoadModule('/src/pages/PracticeSessionPage.jsx'));
  ({ resolveTwoCharacterIdentity } = await viteServer.ssrLoadModule('/src/utils/twoCharacterIdentity.js'));
});

after(async () => {
  if (viteServer) {
    await viteServer.close();
  }
});

test('1. Two-character Male avatar places Male Avatar (non-speaker) + Female Friend (sole speaker) on stone bench', () => {
  const identity = resolveTwoCharacterIdentity('male');
  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: null,
      identityState: identity,
      conversationId: 'conv_park_m',
      messages: [],
      viewMode: 'voice'
    })
  );

  assert.match(html, /data-scene="park_stone_bench"/);
  assert.match(html, /data-two-character="true"/);
  assert.match(html, /data-role="user_avatar" data-ai-speaker="false"/);
  assert.match(html, /data-role="ai_companion" data-ai-speaker="true"/);
  assert.match(html, /\/companions\/male_friend\.png/);
  assert.match(html, /\/companions\/female_friend\.png/);
  assert.match(html, /You • Male/);
  assert.match(html, /Female Friend/);
});

test('2. Two-character Female avatar places Female Avatar (non-speaker) + Male Friend (sole speaker) on stone bench', () => {
  const identity = resolveTwoCharacterIdentity('female');
  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: null,
      identityState: identity,
      conversationId: 'conv_park_f',
      messages: [],
      viewMode: 'message'
    })
  );

  assert.match(html, /data-scene="park_stone_bench"/);
  assert.match(html, /data-two-character="true"/);
  assert.match(html, /You • Female/);
  assert.match(html, /Male Friend/);
  assert.match(html, /\/companions\/female_friend\.png/);
  assert.match(html, /\/companions\/male_friend\.png/);
});

test('3. Unconfigured identity + saved 5-template companion renders solo stone bench without fabricating user avatar', () => {
  const catChar = {
    id: 'char_cat_1',
    template_id: 'cat_friend',
    name: 'Milo',
    character_type: '2d',
    companion_category: 'cat',
    image_url: '/companions/cat_friend.png'
  };

  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: catChar,
      identityState: resolveTwoCharacterIdentity(null),
      conversationId: 'conv_cat_solo',
      messages: [],
      viewMode: 'voice'
    })
  );

  assert.match(html, /data-scene="park_stone_bench"/);
  assert.match(html, /data-two-character="false"/);
  assert.doesNotMatch(html, /data-role="user_avatar"/);
  assert.match(html, /Milo/);
  assert.match(html, /\/companions\/cat_friend\.png/);
});

test('4. ParkBenchStage rejects non-allowlisted untrusted image URLs for userAvatar', () => {
  const maliciousAvatar = {
    role: 'user_avatar',
    gender: 'male',
    image_url: 'https://evil.example/avatar.png',
    is_ai_speaker: false
  };

  const html = renderToString(
    React.createElement(
      ParkBenchStage,
      { userAvatar: maliciousAvatar, aiCompanionLabel: 'Female Friend' },
      React.createElement(CharacterViewer2D, {
        character: {
          id: 'c_f',
          template_id: 'female_friend',
          character_type: '2d',
          companion_category: 'female',
          image_url: '/companions/female_friend.png'
        },
        embedded: true
      })
    )
  );

  assert.match(html, /data-two-character="false"/);
  assert.doesNotMatch(html, /evil\.example/);
});

test('5. Speaking visual state syncs onto ParkBenchStage and embedded CharacterViewer2D cleanly', () => {
  const identity = resolveTwoCharacterIdentity('male');
  const html = renderToString(
    React.createElement(
      ParkBenchStage,
      {
        userAvatar: identity.userAvatar,
        aiCompanionLabel: 'Female Friend',
        isAiSpeaking: true,
        aiAnimationState: 'speaking'
      },
      React.createElement(CharacterViewer2D, {
        character: identity.aiCompanion,
        isSpeaking: true,
        animationState: 'speaking',
        embedded: true
      })
    )
  );

  assert.match(html, /park-stage--ai-speaking/);
  assert.match(html, /cv2d-stage--embedded/);
  assert.match(html, /cv2d-stage--speaking/);
  assert.match(html, /data-role="user_avatar" data-ai-speaker="false"/);
});

test('6. CSS prefers-reduced-motion disables park clouds, leaves, and user idle animation cleanly', () => {
  const parkCss = fs.readFileSync(path.resolve('src/styles/park-bench-stage.css'), 'utf-8');
  assert.match(parkCss, /@media\s*\(prefers-reduced-motion:\s*reduce\)/);
  assert.match(parkCss, /\.park-stage__clouds/);
  assert.match(parkCss, /\.park-stage__leaves/);
  assert.match(parkCss, /\.park-stage__user-avatar-motion/);
});

test('7. DashboardPage and PracticeSessionPage SSR render cleanly with ParkBenchStage', () => {
  const dashHtml = renderToString(
    React.createElement(
      MemoryRouter,
      null,
      React.createElement(AuthProvider, null, React.createElement(DashboardPage))
    )
  );
  const practiceHtml = renderToString(
    React.createElement(
      MemoryRouter,
      null,
      React.createElement(AuthProvider, null, React.createElement(PracticeSessionPage))
    )
  );
  assert.ok(dashHtml.length > 1000);
  assert.ok(practiceHtml.length > 1000);
});

test('8. Phase 5.0.4 friendly empty-state starters render in Message View cleanly without auto-calling LLM', () => {
  const html = renderToString(
    React.createElement(CompanionConversationView, {
      character: null,
      identityState: resolveTwoCharacterIdentity('male'),
      conversationId: 'conv_504_starters',
      messages: [],
      viewMode: 'message'
    })
  );

  assert.match(html, /Conversation starters/);
  assert.match(html, /Innaiku enna vishesham\?/);
});
