/**
 * ASTERIA — Phase 5.0.2: Two-Character Identity Foundation Frontend Tests
 * Verifies role mapping, strict separation of user avatar vs sole AI speaker,
 * user-scoped local cache, 5-template preservation, and DashboardPage SSR.
 */

import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToString } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { createServer } from 'vite';

let viteServer;
let identityMod;
let ShowcaseMod;
let AuthProvider;
let DashboardPage;

before(async () => {
  viteServer = await createServer({
    server: { middlewareMode: true },
    appType: 'custom'
  });
  identityMod = await viteServer.ssrLoadModule('/src/utils/twoCharacterIdentity.js');
  ShowcaseMod = await viteServer.ssrLoadModule('/src/components/studio/CompanionShowcaseGrid.jsx');
  ({ AuthProvider } = await viteServer.ssrLoadModule('/src/context/AuthContext.jsx'));
  ({ default: DashboardPage } = await viteServer.ssrLoadModule('/src/pages/DashboardPage.jsx'));
});

after(async () => {
  if (viteServer) {
    await viteServer.close();
  }
});

function createMockStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    }
  };
}

test('1. Male selection pairs user_avatar=male_friend (non-AI) with ai_companion=female_friend (sole speaker)', () => {
  const state = identityMod.resolveTwoCharacterIdentity('male');
  assert.equal(state.configured, true);
  assert.equal(state.aiSpeakerCount, 1);

  assert.equal(state.userAvatar.gender, 'male');
  assert.equal(state.userAvatar.template_id, 'male_friend');
  assert.equal(state.userAvatar.is_ai_speaker, false);
  assert.equal(state.userAvatar.owns_personality, false);
  assert.equal(state.userAvatar.owns_memory, false);
  assert.equal(state.userAvatar.owns_voice, false);

  assert.equal(state.aiCompanion.gender, 'female');
  assert.equal(state.aiCompanion.template_id, 'female_friend');
  assert.equal(state.aiCompanion.is_ai_speaker, true);
  assert.equal(state.aiCompanion.owns_personality, true);
  assert.equal(state.aiCompanion.owns_memory, true);
  assert.equal(state.aiCompanion.owns_voice, true);
  assert.equal(state.aiCompanion.voice_profile.voice_id, 'asteria_female_friend');
});

test('2. Female selection pairs user_avatar=female_friend (non-AI) with ai_companion=male_friend (sole speaker)', () => {
  const state = identityMod.resolveTwoCharacterIdentity('female');
  assert.equal(state.configured, true);
  assert.equal(state.aiSpeakerCount, 1);
  assert.equal(state.userAvatar.template_id, 'female_friend');
  assert.equal(state.userAvatar.is_ai_speaker, false);
  assert.equal(state.aiCompanion.template_id, 'male_friend');
  assert.equal(state.aiCompanion.is_ai_speaker, true);
  assert.equal(state.aiCompanion.voice_profile.voice_id, 'asteria_male_friend');
});

test('3. Invalid or unset userAvatar stays unconfigured cleanly without creating two AI speakers', () => {
  for (const val of [null, undefined, '', 'kid', 'dog', 'both']) {
    const res = identityMod.resolveTwoCharacterIdentity(val);
    assert.equal(res.configured, false);
    assert.equal(res.aiSpeakerCount, 0);
    assert.equal(res.userAvatar, null);
    assert.equal(res.aiCompanion, null);
  }
});

test('4. resolveAiSpeakerRole preserves saved 5-template companions and routes two-character speaker solely to aiCompanion', () => {
  const state = identityMod.resolveTwoCharacterIdentity('male');
  const pairSpeaker = identityMod.resolveAiSpeakerRole(state, null);
  assert.equal(pairSpeaker.source, 'two_character_pair');
  assert.equal(pairSpeaker.character.template_id, 'female_friend');
  assert.equal(pairSpeaker.voiceProfile.voice_id, 'asteria_female_friend');

  const savedCat = { id: 'c_cat', template_id: 'cat_friend', name: 'Milo' };
  const explicitSpeaker = identityMod.resolveAiSpeakerRole(state, savedCat);
  assert.equal(explicitSpeaker.source, 'saved_companion');
  assert.equal(explicitSpeaker.character.id, 'c_cat');
  assert.equal(explicitSpeaker.voiceProfile.voice_id, 'asteria_cat_friend');
});

test('5. User-scoped cache isolates preferences cleanly across users', () => {
  const storage = createMockStorage();
  identityMod.writeCachedIdentityPreference('usr_a', 'male', storage);
  identityMod.writeCachedIdentityPreference('usr_b', 'female', storage);

  assert.equal(identityMod.readCachedIdentityPreference('usr_a', storage), 'male');
  assert.equal(identityMod.readCachedIdentityPreference('usr_b', storage), 'female');
  assert.equal(identityMod.readCachedIdentityPreference('usr_c', storage), null);
});

test('6. All five predefined companion showcase templates remain intact and DashboardPage SSR passes', () => {
  assert.equal(ShowcaseMod.DEFAULT_SHOWCASE_TEMPLATES.length, 5);
  const html = renderToString(
    React.createElement(
      MemoryRouter,
      null,
      React.createElement(AuthProvider, null, React.createElement(DashboardPage))
    )
  );
  assert.ok(html.length > 1000);
});
