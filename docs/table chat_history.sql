create table public.chat_history (
  id uuid not null default gen_random_uuid (),
  user_id_owner character varying(255) not null,
  session_id character varying(255) not null,
  turn_index integer not null,
  query text not null,
  response text not null,
  summary text null,
  context_summary text null,
  entities jsonb null default '[]'::jsonb,
  embedding public.vector null,
  saliency_score double precision null default 0.5,
  similarity_score double precision null default 0.0,
  frequency_score double precision null default 0.0,
  decay_score double precision null default 1.0,
  composite_score double precision null default 0.5,
  priority_label character varying(20) null,
  access_count integer null default 0,
  last_accessed timestamp with time zone null default now(),
  created_at timestamp with time zone null default now(),
  updated_at timestamp with time zone null default now(),
  constraint chat_history_pkey1 primary key (id),
  constraint unique_user_session_turn unique (user_id_owner, session_id, turn_index),
  constraint chat_history_decay_score_check check (
    (
      (decay_score >= (0)::double precision)
      and (decay_score <= (1)::double precision)
    )
  ),
  constraint chat_history_frequency_score_check check ((frequency_score >= (0)::double precision)),
  constraint chat_history_composite_score_check check (
    (
      (composite_score >= (0)::double precision)
      and (composite_score <= (1)::double precision)
    )
  ),
  constraint chat_history_priority_label_check check (
    (
      (priority_label)::text = any (
        (
          array[
            'high'::character varying,
            'medium'::character varying,
            'low'::character varying
          ]
        )::text[]
      )
    )
  ),
  constraint chat_history_saliency_score_check check (
    (
      (saliency_score >= (0)::double precision)
      and (saliency_score <= (1)::double precision)
    )
  ),
  constraint chat_history_similarity_score_check check (
    (
      (similarity_score >= (0)::double precision)
      and (similarity_score <= (1)::double precision)
    )
  ),
  constraint chat_history_access_count_check check ((access_count >= 0))
) TABLESPACE pg_default;

create trigger update_chat_history_updated_at BEFORE
update on chat_history for EACH row
execute FUNCTION update_updated_at_column ();