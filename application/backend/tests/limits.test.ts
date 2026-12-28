import { expect, test } from 'bun:test'
import { once } from 'node:events'
import { createApp } from '../src/app'
import type { Auth } from '../src/config/auth'
import { envSchema } from '../src/config/env'
import { createLogger } from '../src/config/logger'
import type { DesignService } from '../src/services/design.service'

test('profile limits require a session, reflect configuration and do not use generation attempts', async () => {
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
  let userId = ''
  const auth = {
    api: { getSession: async () => (userId ? { user: { id: userId } } : null) },
  } as unknown as Auth
  const app = createApp(
    env,
    createLogger(env),
    auth,
    {
      dailyUsage: async (id: string) => ({ personal: id === 'one' ? 3 : 0, studio: 8 }),
    } as DesignService,
    async () => true,
  )
  const server = app.listen(0, '127.0.0.1')
  try {
    await once(server, 'listening')
    const address = server.address()
    if (!address || typeof address === 'string') throw new Error('Missing test port')
    const url = 'http://127.0.0.1:' + address.port + '/api/designs/limits'
    expect((await fetch(url)).status).toBe(401)
    userId = 'one'
    for (let i = 0; i < 6; i++) {
      const response = await fetch(url)
      expect(response.status).toBe(200)
      expect(response.headers.has('RateLimit')).toBe(false)
      expect(await response.json()).toEqual({
        perMinute: 5,
        userDaily: 7,
        studioDaily: 21,
        mode: 'mock',
        remaining: { perMinute: 5, userDaily: 4, studioDaily: 13 },
      })
    }
    // Invalid submissions count against the minute window but never reach inference.
    for (let i = 0; i < 6; i++) {
      const response = await fetch(url.replace('/limits', ''), { method: 'POST' })
      expect(response.status).toBe(i < 5 ? 415 : 429)
    }
    const remaining = async () =>
      ((await (await fetch(url)).json()) as { remaining: object }).remaining
    expect(await remaining()).toEqual({ perMinute: 0, userDaily: 4, studioDaily: 13 })
    userId = 'two'
    expect(await remaining()).toEqual({ perMinute: 5, userDaily: 7, studioDaily: 13 })
  } finally {
    server.close()
  }
})
