import copy
import json
import unittest

from competition.personal_assistant.calendar_context import enrich
from competition.personal_assistant.simulator import PersonalAssistantSimulator

EVENT = {"start": "2024-02-29T00:10:00+14:00", "end": "2024-02-29T01:10:00+14:00"}
CALENDAR = "list_calendar_events"


def call(key="call1", name=CALENDAR):
    return {"id": key, "type": "function", "function": {"name": name, "arguments": "{}"}}


def assistant(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def reply(*events, key="call1", **fields):
    return {"role": "tool", "tool_call_id": key, "content": json.dumps({"events": list(events), **fields})}


class CalendarContextTests(unittest.TestCase):
    def unchanged(self, payload):
        before = copy.deepcopy(payload)
        self.assertIs(enrich(payload), payload)
        self.assertEqual(payload, before)

    def test_simulator_observations_are_the_only_source(self):
        day = "2028-01-01"
        event = {
            "eventKey": "ev1",
            "title": "Friday review",
            "start": day + "T13:10:00+00:00",
            "end": day + "T14:30:00+00:00",
        }
        world = {"today": day, "events": [event], "tasks": [{"date": day, "events": [EVENT]}]}
        simulator = PersonalAssistantSimulator(world)
        for name in (CALENDAR, "day_plan"):
            content = simulator.call(name, {})
            response = {"role": "tool", "tool_call_id": "call1", "name": name, "content": content}
            payload = {
                "messages": [
                    {"role": "user", "content": "Monday " + content},
                    assistant(call(name=name)),
                    response,
                ],
                "tools": [{"type": "function", "function": {"name": name}}],
                "temperature": 0,
            }
            original = copy.deepcopy(payload)
            result = enrich(payload)
            self.assertEqual(payload, original)
            self.assertIsNot(result, payload)
            self.assertIsNot(result["messages"], payload["messages"])
            expected = json.loads(content)
            expected["events"][0]["startWeekday"] = "Saturday"
            original["messages"][-1]["content"] = json.dumps(expected)
            self.assertEqual(result, original)
            self.unchanged(result)

    def test_offsets_leap_day_and_cross_date_span(self):
        overnight = {"start": "2024-03-02T23:59:59.001-08:00", "end": "2024-03-03T00:01-08:00"}
        dst = {"start": "2024-11-03T01:50-04:00", "end": "2024-11-03T01:10-05:00"}
        utc = {"start": "2025-01-01T00:00Z"}
        payload = {"messages": [assistant(call()), reply(EVENT, overnight, dst, utc)]}
        result = enrich(payload)
        self.assertEqual(
            json.loads(result["messages"][-1]["content"])["events"],
            [
                {**EVENT, "startWeekday": "Thursday"},
                {**overnight, "startWeekday": "Saturday", "endWeekday": "Sunday"},
                {**dst, "startWeekday": "Sunday"},
                {**utc, "startWeekday": "Wednesday"},
            ],
        )

    def test_mixed_parallel_calls_in_reverse_order_and_multiple_turns(self):
        messages = [
            assistant(call("a"), call("b", "search_mail")),
            reply(EVENT, key="b"),
            reply(EVENT, key="a"),
            assistant(call("c", "day_plan")),
            reply(EVENT, key="c", date="2022-05-09", routines=[EVENT], weather=[EVENT]),
        ]
        updated = enrich({"messages": messages})["messages"]
        self.assertEqual([i for i, msg in enumerate(messages) if msg != updated[i]], [2, 4])
        self.assertEqual(json.loads(updated[4]["content"])["weather"], [EVENT])
        self.assertEqual(json.loads(updated[4]["content"])["routines"], [EVENT])
        self.assertEqual(json.loads(updated[4]["content"])["events"][0]["startWeekday"], "Thursday")

    def test_unrelated_tools_existing_fields_and_empty_results(self):
        for name in ("search_mail", "check_time", "find_free_time", "list_calendar_events_extra"):
            self.unchanged({"messages": [assistant(call(name=name)), reply(EVENT)]})
        for response in (
            reply(),
            reply(EVENT, error="failed"),
            reply({**EVENT, "isAllDay": True}),
            reply({**EVENT, "startWeekday": "existing"}),
            reply({**EVENT, "endWeekday": None}),
            reply({**EVENT, "weekday": "existing"}),
            {**reply(), "content": json.dumps({"nested": {"events": [EVENT]}})},
        ):
            self.unchanged({"messages": [assistant(call()), response]})

    def test_malformed_dates_and_inconsistent_intervals(self):
        for value in (
            None,
            123,
            "2024-02-29",
            "2024-02-29T12:00",
            "2024-02-30T12:00Z",
            "2024-02-29T12:00+00:90",
            "2024-02-29T12:00-00:00",
            "2024-02-29T12:00+24:00",
            "2024-02-29T12:00Z trailing",
        ):
            self.unchanged({"messages": [assistant(call()), reply({"start": value})]})
        for end in ("bad", EVENT["start"], "2024-02-28T23:00:00+14:00"):
            self.unchanged({"messages": [assistant(call()), reply({**EVENT, "end": end})]})

    def test_does_not_guess_tool_identity(self):
        request, response = assistant(call()), reply(EVENT)
        user = {"role": "user", "content": json.dumps(request)}
        for messages in (
            [response],
            [response, request],
            [user, response],
            [request, user, response],
            [request, reply(EVENT, key="other")],
            [request, {**response, "name": "day_plan"}],
            [request, response, response],
            [request, response, request, response],
            [assistant(call(), call()), response],
            [assistant(call(), call("b")), response],
            [assistant(call("")), reply(EVENT, key="")],
            [assistant({"id": "call1", "type": "function"}), response],
            [assistant({**call(), "type": "other"}), response],
            [assistant({**call(), "function": {"name": CALENDAR, "arguments": "{"}}), response],
        ):
            self.unchanged({"messages": messages})

    def test_malformed_and_ambiguous_objects(self):
        for payload in ({}, {"messages": {}}, {"messages": [None]}, {"messages": [{"role": "unknown"}]}):
            self.unchanged(payload)
        for content in (
            None,
            [],
            "{",
            "null",
            '{"events":[],"events":[]}',
            '{"events":[{"start":"2024-03-01T00:00Z","start":"2024-03-02T00:00Z"}]}',
            '{"events":[{"start":"2024-03-01T00:00Z"}],"other":NaN}',
            json.dumps({"events": [EVENT, "invalid"]}),
            json.dumps({"events": [EVENT, {"start": "invalid"}]}),
        ):
            self.unchanged({"messages": [assistant(call()), {**reply(), "content": content}]})
