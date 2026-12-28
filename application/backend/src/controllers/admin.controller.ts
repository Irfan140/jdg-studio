import type { RequestHandler } from 'express'
import type { AdminService } from '../services/admin.service'
import { dashboardSchema } from '../schemas/admin.schema'

export function adminController(service: AdminService) {
  const access: RequestHandler = async (_req, res) => {
    res.json({ admin: await service.access(res.locals.userId) })
  }
  const dashboard: RequestHandler = async (req, res) => {
    res.json(await service.dashboard(res.locals.userId, dashboardSchema.parse(req.query)))
  }
  return { access, dashboard }
}
