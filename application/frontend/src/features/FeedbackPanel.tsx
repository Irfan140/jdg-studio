import { useState } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Star } from 'lucide-react'
import { toast } from 'sonner'
import {
  feedbackLimit,
  ratingLabels,
  type Design,
  type Feedback,
  type SavedFeedback,
} from '../../../shared/studio'
import { request } from '../lib/api'
import { Button } from '../components/ui'

export function FeedbackPanel({ design }: { design: Design }) {
  const cache = useQueryClient()
  const [draft, setDraft] = useState<Feedback | null>(null)
  const rating = draft?.rating ?? design.rating ?? 0
  const comment = draft?.comment ?? design.feedbackComment ?? ''
  const save = useMutation({
    mutationFn: (input: Feedback | null) =>
      request<SavedFeedback>('/' + design.id + '/feedback', input ? 'PUT' : 'DELETE', input),
    onSuccess: (fields) => {
      cache.setQueryData<Design>(['designs', design.id], (old) => old && { ...old, ...fields })
      setDraft(null)
      toast.success(fields.rating ? 'Feedback saved' : 'Feedback removed')
    },
  })
  return (
    <fieldset className="feedback" disabled={save.isPending}>
      <legend>{design.mode === 'mock' ? 'Rate this mock preview' : 'Rate this design'}</legend>
      <div className="feedback-stars">
        {ratingLabels.map((label, index) => (
          <button
            key={label}
            type="button"
            aria-label={index + 1 + ' of 5, ' + label}
            aria-pressed={rating === index + 1}
            onClick={() => setDraft({ rating: index + 1, comment })}
          >
            <Star size={22} fill={index < rating ? 'currentColor' : 'none'} />
          </button>
        ))}
        <span>{ratingLabels[rating - 1]}</span>
      </div>
      {draft ? (
        <div className="stack">
          <label>
            Comment (optional)
            <textarea
              rows={2}
              maxLength={feedbackLimit}
              value={comment}
              placeholder="What worked or what was missing?"
              onChange={(e) => setDraft({ rating, comment: e.target.value })}
            />
          </label>
          <div className="row">
            <Button type="button" onClick={() => save.mutate({ rating, comment })}>
              {save.isPending ? 'Saving…' : 'Save feedback'}
            </Button>
            <button
              type="button"
              onClick={() => {
                setDraft(null)
                save.reset()
              }}
            >
              Cancel
            </button>
          </div>
        </div>
      ) : design.rating ? (
        <>
          {comment && <p>{comment}</p>}
          <div className="row">
            <button
              type="button"
              className="textlink"
              onClick={() => setDraft({ rating, comment })}
            >
              Edit feedback
            </button>
            <button type="button" onClick={() => save.mutate(null)}>
              Remove feedback
            </button>
          </div>
        </>
      ) : null}
      {save.isError && <p role="alert">Couldn’t update feedback. Please try again.</p>}
    </fieldset>
  )
}
