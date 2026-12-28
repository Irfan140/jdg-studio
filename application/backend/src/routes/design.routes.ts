import { Router } from 'express'
import { rateLimit } from 'express-rate-limit'
import type { Auth } from '../config/auth'
import { requireUser } from '../middleware/auth.middleware'
import { designController, type GenerationLimits } from '../controllers/design.controller'
import type { DesignService } from '../services/design.service'

export function designRoutes(auth: Auth, service: DesignService, limits: GenerationLimits) {
  const router = Router()
  const limit = rateLimit({
    windowMs: 60_000,
    limit: limits.perMinute,
    keyGenerator: (_req, res) => res.locals.userId,
    standardHeaders: 'draft-7',
    legacyHeaders: false,
    message: { error: 'GENERATION_LIMIT' },
  })
  const controller = designController(service, limits, async (userId) => {
    const window = await limit.getKey(userId)
    return window?.resetTime && window.resetTime.getTime() > Date.now() ? window.totalHits : 0
  })
  router.use(requireUser(auth))
  router.post('/', limit, controller.create)
  router.get('/', controller.list)
  router.get('/limits', controller.limits)
  router.get('/:id', controller.get)
  router.get('/:id/image', controller.image)
  router.put('/:id/feedback', controller.feedback)
  router.delete('/:id/feedback', controller.feedback)
  router.patch('/:id', controller.favorite)
  router.delete('/:id', controller.remove)
  return router
}
