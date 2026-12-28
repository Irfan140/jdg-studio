import { expect, test } from 'bun:test'
import { once } from 'node:events'
import { createApp } from '../src/app'
import type { Auth } from '../src/config/auth'
import { envSchema } from '../src/config/env'
import { createLogger } from '../src/config/logger'
import type { DesignService } from '../src/services/design.service'

test('studio limits require a session, reflect configuration and do not use generation attempts', async () => {
  const env = envSchema.parse({
    NODE_ENV: 'test',
    BETTER_AUTH_URL: 'https://api.example.test',
    FRONTEND_ORIGIN: 'https://studio.example.test',
    BETTER_AUTH_SECRET: crypto.randomUUID(),
    DATABASE_URL: 'postgresql://localhost/test',
    INFERENCE_URL: 'http://localhost:8000',
    INFERENCE_API_KEY: crypto.randomUUID(),
    LIVE_USER_DAILY_LIMIT: 7,
    LIVE_DAILY_LIMIT: 21,
    LOG_LEVEL: 'silent',
  })
  let signedIn = false
  const auth = {
    api: { getSession: async () => (signedIn ? { user: { id: 'test' } } : null) },
  } as unknown as Auth
  const app = createApp(env, createLogger(env), auth, {} as DesignService, async () => true)
  const server = app.listen(0, '127.0.0.1')
  try {
    await once(server, 'listening')
    const address = server.address()
    if (!address || typeof address === 'string') throw new Error('Missing test port')
    const url = 'http://127.0.0.1:' + address.port + '/api/designs/limits'
    expect((await fetch(url)).status).toBe(401)
    signedIn = true
    for (let i = 0; i < 6; i++) {
      const response = await fetch(url)
      expect(response.status).toBe(200)
      expect(response.headers.has('RateLimit')).toBe(false)
      expect(await response.json()).toEqual({
        perMinute: 5,
        userDaily: 7,
        studioDaily: 21,
        mode: 'mock',
      })
    }
  } finally {
    server.close()
  }
})
