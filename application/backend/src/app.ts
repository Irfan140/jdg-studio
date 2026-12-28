import { adminController } from './controllers/admin.controller'
import type { AdminService } from './services/admin.service'
import { requireUser } from './middleware/auth.middleware'
import { rateLimit } from 'express-rate-limit'
import express from 'express'
import helmet from 'helmet'
import { toNodeHandler } from 'better-auth/node'
import type { Logger } from 'pino'
import type { Env } from './config/env'
import type { Auth } from './config/auth'
import type { DesignService } from './services/design.service'
import { requestLogger } from './config/logger'
import { designRoutes } from './routes/design.routes'
import { allowFrontend } from './middleware/origin.middleware'
import { errorHandler } from './middleware/error.middleware'

export function createApp(
  env: Env,
  logger: Logger,
  auth: Auth,
  designs: DesignService,
  ready: () => Promise<boolean>,
  admin?: AdminService,
) {
  const app = express()
  app.disable('x-powered-by')
  if (env.TRUST_LOCAL_PROXY === 'true') app.set('trust proxy', 'loopback')
  if (env.TRUST_LOCAL_PROXY === 'docker') app.set('trust proxy', 1)
  app.use(requestLogger(logger))
  app.use(helmet({ strictTransportSecurity: env.NODE_ENV === 'production' }))
  app.use(allowFrontend(env))
  app.get('/health', (_req, res) => {
    res.json({ status: 'ok' })
  })
  app.get('/ready', async (_req, res) => {
    const ok = await ready()
    res
      .set('Cache-Control', 'no-store')
      .status(ok ? 200 : 503)
      .json({ status: ok ? 'ready' : 'unavailable' })
  })
  app.post(
    ['/api/auth/sign-in/*method', '/api/auth/sign-up/*method'],
    rateLimit({
      windowMs: 60_000,
      limit: 10,
      standardHeaders: 'draft-7',
      legacyHeaders: false,
      message: { code: 'AUTH_LIMIT', message: 'Too many sign-in attempts. Try again in a minute.' },
    }),
  )
  // Better Auth reads the original request stream, before Express parses JSON.
  app.all(
    '/api/auth/*splat',
    (_req, res, next) => {
      res.set('Cache-Control', 'private, no-store')
      next()
    },
    toNodeHandler(auth),
  )
  app.use(express.json({ limit: '16kb' }))
  if (admin) {
    const controller = adminController(admin)
    app.get('/api/admin/access', requireUser(auth), controller.access)
    app.get('/api/admin/dashboard', requireUser(auth), controller.dashboard)
  }
  app.use(
    '/api/designs',
    designRoutes(auth, designs, {
      perMinute: 5,
      userDaily: env.LIVE_USER_DAILY_LIMIT,
      studioDaily: env.LIVE_DAILY_LIMIT,
      mode: env.INFERENCE_MODE,
    }),
  )
  app.use((_req, res) => {
    res.status(404).json({ error: 'NOT_FOUND' })
  })
  app.use(errorHandler)
  return app
}
